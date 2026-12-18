"""Stage 2: L_RL + w_p L_prior on whole CIGT groups (Eqs. reward and grpo). The response is the option letter read
after the readout prompt at max(tau_q, tau_ev), so each response has one token and the G responses of a member share
one forward pass. P_ref is the Stage 1 model: its trainable parameters are kept and swapped in for the KL term.

train.group_reward=false sets nu = 0 (the row before '+ group reward' of Table abl_cigt keeps Stage 1 only; this
switch gives the per-member GRPO variant).

python -m cosar.train.stage2 --config ... --init_from runs/<name>/stage1/ckpt"""
import argparse

import torch

from ..models.build import load_table
from .common import finish, load_item, make_builder, make_model, optimizer, readout_logprobs, setup, swapped, trainable_state
from .data import TrainData
from .grpo import advantages, group_rewards, grpo_loss

LETTERS = "ABCDEFGH"


def sample_letters(logp_full, opt_ids, G, temperature, gen):
    p = torch.softmax(logp_full[opt_ids] / temperature, -1)
    return torch.multinomial(p.cpu(), G, replacement=True, generator=gen)


def train(cfg, out, log, init_from):
    t = cfg.get("train", {})
    table = load_table(cfg)
    model, table = make_model(cfg, table, init_from)
    model.train()
    data = TrainData(cfg, table, "train", int(cfg.get("seed", 0)) + 1)
    builder = make_builder(cfg, table, train=True)
    opt, params = optimizer(model, 2, cfg)
    ref_state = trainable_state(model)
    G = int(t.get("G", 8))
    nu = float(t.get("nu", 1.0)) if t.get("group_reward", True) else 0.0
    eps, w_kl, w_p = float(t.get("eps_clip", 0.2)), float(t.get("w_kl", 0.04)), float(t.get("w_p", 0.1))
    temp, inner = float(t.get("sample_temperature", 1.0)), int(t.get("ppo_epochs", 1))
    steps, groups_per_step = int(t.get("steps_stage2", 1000)), int(t.get("groups_per_step", 2))
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    log(stage=2, G=G, nu=nu, **data.summary())
    for step in range(steps):
        batch = [data.group_batch() for _ in range(groups_per_step)]
        rollouts = []
        for items in batch:
            loaded = [load_item(builder, it) for it in items]
            opt_ids = model.bb.option_ids(len(items[0].options))
            with torch.no_grad():
                lp_old = [readout_logprobs(model, it, ld) for it, ld in zip(items, loaded)]
                with swapped(model, ref_state):
                    lp_ref = [readout_logprobs(model, it, ld) for it, ld in zip(items, loaded)]
            picks = torch.stack([sample_letters(lp, opt_ids, G, temp, gen) for lp in lp_old])
            truth = torch.tensor([LETTERS.index(it.answer) for it in items])
            correct = (picks == truth[:, None]).float()
            r = group_rewards(correct, nu)
            adv = advantages(r)
            tok = torch.tensor(opt_ids)[picks]
            rollouts.append((items, loaded, tok, adv, lp_old, lp_ref, correct, r))
        stats = dict(acc=0.0, group_all=0.0, reward=0.0, loss=0.0)
        for _ in range(inner):
            for items, loaded, tok, adv, lp_old, lp_ref, correct, r in rollouts:
                K = len(items)
                for k, (it, ld) in enumerate(zip(items, loaded)):
                    lp_new = readout_logprobs(model, it, ld)
                    dev = lp_new.device
                    idx = tok[k].to(dev)
                    loss = grpo_loss(lp_new[idx][:, None], lp_old[k][idx].to(dev)[:, None], lp_ref[k][idx].to(dev)[:, None],
                                     adv[k].to(dev), torch.ones(len(idx), 1, device=dev), eps, w_kl)
                    (loss / (K * len(rollouts))).backward()
                    stats["loss"] += loss.item() / (K * len(rollouts) * inner)
        lp = model.prior.loss()
        (w_p * lp).backward()
        torch.nn.utils.clip_grad_norm_(params, float(t.get("clip_grad", 1.0)))
        opt.step()
        opt.zero_grad(set_to_none=True)
        for items, loaded, tok, adv, lp_old, lp_ref, correct, r in rollouts:
            stats["acc"] += float(correct.mean()) / len(rollouts)
            stats["group_all"] += float(correct.prod(0).mean()) / len(rollouts)
            stats["reward"] += float(r.mean()) / len(rollouts)
        if step % int(t.get("log_every", 10)) == 0 or step == steps - 1:
            log(stage=2, step=step, prior=lp.item(), **stats)
        if t.get("save_every") and step > 0 and step % int(t["save_every"]) == 0:
            finish(model, out / f"step{step}", log, dict(step=step))
    finish(model, out, log, dict(stage=2, steps=steps, G=G, nu=nu))
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--init_from", required=True)
    args = ap.parse_args(argv)
    cfg, out, log = setup(args.config, args.set, 2)
    train(cfg, out, log, args.init_from)


if __name__ == "__main__":
    main()
