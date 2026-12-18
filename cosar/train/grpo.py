"""Group-reward policy optimisation (Eqs. reward and grpo). For each member k of a group, G responses are sampled and
the j-th responses of all members are paired, so the group term of response j is earned only if all members' j-th
responses are correct."""
import torch


def group_rewards(correct, nu):
    """correct: (K, G) 0/1 tensor. r_kj = 1[y_kj correct] + nu * prod_k' 1[y_k'j correct]."""
    c = correct.float()
    return c + nu * c.prod(0, keepdim=True)


def advantages(r, eps=1e-6):
    """Reward standardised over the G responses of each member (rows)."""
    mu, sd = r.mean(1, keepdim=True), r.std(1, unbiased=False, keepdim=True)
    return (r - mu) / (sd + eps)


def grpo_loss(logp_new, logp_old, logp_ref, adv, mask, eps_clip=0.2, w_kl=0.04):
    """Token-level clipped objective of Eq. (grpo), averaged over the tokens of each response and over responses, plus
    w_kl * KL(P || P_ref) with the unbiased k3 estimator exp(ref - new) - (ref - new) - 1.
    logp_*: (N, T) per-token log-probabilities, adv: (N,), mask: (N, T)."""
    ratio = torch.exp(logp_new - logp_old)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * a)
    d = logp_ref - logp_new
    kl = torch.exp(d) - d - 1
    per_tok = -(surr - w_kl * kl) * mask
    return (per_tok.sum(1) / mask.sum(1).clamp_min(1)).mean()


def expected_group_term(probs, labels, nu):
    """Expected group term nu * E[prod_k 1[y_k correct]] for independent per-member answer distributions:
    probs (K, n_options), labels (K,). Used by the tests of the claims after Eq. (grpo)."""
    return nu * float(torch.prod(probs[torch.arange(len(labels)), labels]))
