"""Group reward (Eq. reward), advantages and the clipped objective (Eq. grpo), and the claims after Eq. (grpo):
the group term is zero for a predictor that ignores the audio, at most nu/K in expectation for a shortcut whose answer is
independent of the label, and nu for a policy that binds correctly."""
import itertools

import numpy as np
import torch

from cosar.train.grpo import advantages, expected_group_term, group_rewards, grpo_loss


def test_group_reward_formula():
    c = torch.tensor([[1, 1, 0], [1, 0, 0]])
    r = group_rewards(c, nu=0.5)
    assert torch.allclose(r, torch.tensor([[1.5, 1.0, 0.0], [1.5, 0.0, 0.0]]))


def test_advantages_standardised():
    r = torch.tensor([[1.0, 2.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    a = advantages(r)
    assert torch.allclose(a.mean(1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(a[0].std(unbiased=False), torch.tensor(1.0), atol=1e-4)
    assert torch.all(a[1] == 0)


def test_group_term_zero_for_audio_blind_predictor():
    """Same answer for every member (members have distinct labels): the product is zero."""
    labels = torch.tensor([0, 1, 2])
    for a in range(3):
        c = (torch.full((3, 1), a) == labels[:, None]).float()
        assert float(group_rewards(c, 1.0)[0, 0] - c[0, 0]) == 0.0


def test_group_term_bound_for_independent_shortcut():
    """A shortcut whose answer is independent of the labels earns at most nu / K in expectation."""
    rng = np.random.default_rng(0)
    K, nu = 3, 1.0
    labels = torch.tensor([0, 1, 2])
    for _ in range(20):
        p = torch.tensor(rng.dirichlet(np.ones(3)), dtype=torch.float32)
        joint = 0.0
        for ans in itertools.product(range(3), repeat=K):
            pr = float(torch.prod(p[list(ans)]))
            joint += pr * float(all(a == l for a, l in zip(ans, labels.tolist())))
        assert joint * nu <= nu / K + 1e-9
        assert np.isclose(joint * nu, expected_group_term(p[None].repeat(K, 1), labels, nu))


def test_binding_policy_earns_full_group_term():
    labels = torch.tensor([2, 0, 1])
    probs = torch.nn.functional.one_hot(labels, 3).float()
    assert expected_group_term(probs, labels, 0.7) == 0.7


def test_grpo_gradient_direction():
    """Positive advantage raises the log-probability of the sampled token; at ratio one the KL term has no gradient."""
    logits = torch.zeros(1, 4, requires_grad=True)
    lp = torch.log_softmax(logits, -1)
    tok = torch.tensor([2])
    lp_tok = lp[0, tok][:, None]
    loss = grpo_loss(lp_tok, lp_tok.detach(), lp_tok.detach(), torch.tensor([1.0]), torch.ones(1, 1))
    loss.backward()
    assert logits.grad[0, 2] < 0 and torch.all(logits.grad[0, [0, 1, 3]] > 0)


def test_grpo_clip():
    lp_new = torch.tensor([[0.0]], requires_grad=True)
    lp_old = torch.tensor([[-1.0]])
    loss = grpo_loss(lp_new, lp_old, lp_new.detach(), torch.tensor([1.0]), torch.ones(1, 1), eps_clip=0.2, w_kl=0.0)
    loss.backward()
    assert float(lp_new.grad) == 0.0
