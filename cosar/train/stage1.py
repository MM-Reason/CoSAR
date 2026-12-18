"""Stage 1: L_SFT + w_d L_det + w_p L_prior on CIGT groups mixed with natural data (Section 4.6), and the supervised
objectives of the retrained audio-visual baselines (train.objective):

  cosar        L_SFT + w_d L_det + w_p L_prior (prior and det terms vanish when their weights are 0)
  answer_sft   L_SFT only (answer-only SFT baseline; run with cpa.enabled=false)
  syncra       L_SFT + w_c L_contrast, within-video audio-visual InfoNCE per chunk (SyncRA-style)
  acpo         L_SFT + w_pref DPO, chosen = the member's answer, rejected = the answer of a sibling member under the
               same video and question, reference = the model at the start of the stage (ACPO-style)
  The OmniVinci-style baseline is answer_sft with model.temporal_encoding=true.

python -m cosar.train.stage1 --config configs/main/minicpmo45_cosar.yaml"""
import argparse
import random

import torch

from ..models.build import load_table
from .common import (answer_logprob, finish, forward_item, load_item, make_builder, make_model, optimizer, setup,
                     swapped, trainable_state)
from .data import TrainData
from .losses import dpo_loss


def item_loss(model, builder, item, cfg, objective, ref_state=None, siblings=()):
    t = cfg.get("train", {})
    loaded = load_item(builder, item)
    pref = None
    if objective == "acpo":
        rej = [s.answer for s in siblings if s.answer != item.answer]
        if rej:
            r = random.choice(rej)
            with torch.no_grad(), swapped(model, ref_state):
                ref_c = answer_logprob(model, forward_item(model, item, cfg, loaded))
                ref_r = answer_logprob(model, forward_item(model, item, cfg, loaded, answer_text=r))
            pref = (r, ref_c, ref_r)
    out = forward_item(model, item, cfg, loaded)
    loss = out["sft"]
    terms = dict(sft=out["sft"].item())
    if objective == "cosar":
        if float(t.get("w_d", 0.5)) > 0:
            loss = loss + float(t.get("w_d", 0.5)) * out["det"]
            terms["det"] = out["det"].item()
    elif objective == "syncra":
        loss = loss + float(t.get("w_c", 0.1)) * out["syncra"]
        terms["contrast"] = out["syncra"].item()
    elif objective == "acpo" and pref is not None:
        r, ref_c, ref_r = pref
        lp_c = answer_logprob(model, out)
        lp_r = answer_logprob(model, forward_item(model, item, cfg, loaded, answer_text=r))
        lpref = dpo_loss(lp_c[None], lp_r[None], ref_c[None], ref_r[None], float(t.get("dpo_beta", 0.1)))
        loss = loss + float(t.get("w_pref", 1.0)) * lpref
        terms["pref"] = lpref.item()
    return loss, terms


def train(cfg, out, log, init_from=None):
    t = cfg.get("train", {})
    objective = t.get("objective", "cosar")
    table = load_table(cfg)
    model, table = make_model(cfg, table, init_from)
    model.train()
    data = TrainData(cfg, table, "train", int(cfg.get("seed", 0)))
    log(stage=1, objective=objective, **data.summary(), extra_params=model.extra_parameters())
    builder = make_builder(cfg, table, train=True)
    opt, params = optimizer(model, 1, cfg)
    ref_state = trainable_state(model) if objective == "acpo" else None
    steps, accum = int(t.get("steps", 2000)), int(t.get("grad_accum", 1))
    w_p = float(t.get("w_p", 0.1)) if objective == "cosar" else 0.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(t.get("warmup", 50)))))
    for step in range(steps):
        tot, nb = {}, 0
        for _ in range(accum):
            kind, items = data.stage1_batch(int(t.get("natural_batch", 4)))
            for it in items:
                sib = [x for x in items if x.gid == it.gid and x.k != it.k]
                loss, terms = item_loss(model, builder, it, cfg, objective, ref_state, sib)
                (loss / (len(items) * accum)).backward()
                for k, v in terms.items():
                    tot[k] = tot.get(k, 0.0) + v
                nb += 1
        if w_p > 0:
            lp = model.prior.loss()
            (w_p * lp).backward()
            tot["prior"] = lp.item() * nb
        torch.nn.utils.clip_grad_norm_(params, float(t.get("clip_grad", 1.0)))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % int(t.get("log_every", 10)) == 0 or step == steps - 1:
            log(stage=1, step=step, lr=sched.get_last_lr()[0], **{k: v / max(nb, 1) for k, v in tot.items()})
        if t.get("save_every") and step > 0 and step % int(t["save_every"]) == 0:
            finish(model, out / f"step{step}", log, dict(step=step))
    finish(model, out, log, dict(stage=1, steps=steps, objective=objective))
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--init_from", default=None)
    args = ap.parse_args(argv)
    cfg, out, log = setup(args.config, args.set, 1)
    train(cfg, out, log, args.init_from)


if __name__ == "__main__":
    main()
