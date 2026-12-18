"""Stage 3 on the dev pool, with the model frozen (Section 4.6 and CHA, Section 4.4):

  temperature  for a1-hat, fitted by NLL on the clock steps at which the evidence is complete (t >= tau_ev)
  a0[family]   accuracy at the steps before the evidence (t < tau_ev); a1[family] the accuracy after it
  stop head    logistic head on the readout state toward 1[t >= T*], with T* the optimal deadline of Theorem 2 for the
               item's true anchor (type-conditioned law of its sound type, pooled law for visual anchors) and
               theta = lam / (a1[family] - a0[family]): the distilled controller
  trigger head the same head toward 1[t >= tau_ev]: the StreamReady-style learned trigger baseline

Writes <out>/calib.json, read by cosar.eval.savr --calib, and the checkpoint with the trained stop head.

python -m cosar.train.stage3 --config ... --init_from runs/<name>/stage2/ckpt"""
import argparse
import json
import math

import numpy as np
import torch

from ..coupling.hazard import AUDIO as H_AUDIO, VISUAL as H_VISUAL, ArrivalLaw, arrival_mass, deadline_argmax
from ..eval.savr import load_items
from ..infer.algorithm1 import run_item
from ..infer.cha import pooled_prior, safe_theta
from ..infer.controllers import Controller
from ..models.build import load_table
from ..models.prior import AUDIO, VISUAL
from .common import finish, make_builder, make_model, setup

LETTERS = "ABCDEFGH"


class Recorder(Controller):
    """Never answers; keeps the option logits and the readout state of every clock step after the query."""
    name = "recorder"

    def __init__(self, max_steps=24):
        self.max_steps, self.rows = max_steps, []

    def reset(self, item):
        self.item, self.cur = item, []

    def decide(self, v):
        self.cur.append((v.t, v.read["logits"].float().cpu(), v.read["h_last"].float().cpu().half()))
        return None

    def flush(self):
        cur = self.cur
        if len(cur) > self.max_steps:
            keep = np.unique(np.linspace(0, len(cur) - 1, self.max_steps).round().astype(int))
            cur = [cur[i] for i in keep]
        self.rows.append((self.item, cur))
        self.cur = []


def fit_temperature(logits, labels, iters=200):
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / logT.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.detach().exp().clamp(0.05, 20.0))


def fit_head(X, y, l2=1e-3, iters=300):
    X = X.float()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos = float(y.mean())
    pw = torch.tensor((1 - pos) / max(pos, 1e-6))
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y, pos_weight=pw) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w_raw = (w / sd).detach()
    b_raw = (b - (w * mu / sd).sum()).detach()
    acc = float((((X @ w_raw + b_raw) > 0).float() == y).float().mean())
    return w_raw, float(b_raw), acc


def true_law(item, table, pooled):
    if item.anchor_modality == "audio" and item.anchor_type >= 0:
        return ArrivalLaw(arrival_mass(table.lag_mass(item.anchor_type), H_AUDIO), float(table.pi[item.anchor_type]))
    mass, pi = pooled[AUDIO if item.anchor_modality == "audio" else VISUAL]
    return ArrivalLaw(arrival_mass(mass, H_AUDIO if item.anchor_modality == "audio" else H_VISUAL), pi)


def calibrate(model, builder, items, table, lam, horizon=30.0, max_steps=24, log=print):
    rec = Recorder(max_steps)
    for i, it in enumerate(items):
        run_item(model, builder, it, rec, {}, "paused", record=False)
        rec.flush()
        if i % 50 == 0:
            log(stage=3, collected=i + 1, of=len(items))
    steps = [(it, t, lg, h) for it, cur in rec.rows for t, lg, h in cur]
    post = [(it, lg) for it, t, lg, h in steps if t >= it.tau_ev - 1e-6]
    T = fit_temperature(torch.stack([lg for _, lg in post]), torch.tensor([LETTERS.index(it.answer) for it, _ in post])) if post else 1.0
    corr = lambda it, lg: float(LETTERS[int(lg.argmax())] == it.answer)
    fams = sorted({it.family for it, *_ in steps})
    a0, a1 = {}, {}
    for f in fams:
        pre = [corr(it, lg) for it, t, lg, h in steps if it.family == f and t < it.tau_ev - 1e-6]
        aft = [corr(it, lg) for it, t, lg, h in steps if it.family == f and t >= it.tau_ev - 1e-6]
        if pre:
            a0[f] = float(np.mean(pre))
        if aft:
            a1[f] = float(np.mean(aft))
    pre_all = [corr(it, lg) for it, t, lg, h in steps if t < it.tau_ev - 1e-6]
    a0_default = float(np.mean(pre_all)) if pre_all else None
    pooled = pooled_prior(table)
    T_star = {}
    for it, cur in rec.rows:
        f = it.family
        theta = safe_theta(lam, a1.get(f, 1.0), a0.get(f, a0_default if a0_default is not None else 1.0 / len(it.options)))
        law = true_law(it, table, pooled)
        T_star[it.key()] = deadline_argmax(law, it.anchor_onset, it.tau_q, theta, horizon=horizon)
    X = torch.stack([h for *_, h in steps]).float()
    y_stop = torch.tensor([float(t >= T_star[it.key()] - 1e-6) for it, t, _, _ in steps])
    y_trig = torch.tensor([float(t >= it.tau_ev - 1e-6) for it, t, _, _ in steps])
    w_s, b_s, acc_s = fit_head(X, y_stop)
    w_t, b_t, acc_t = fit_head(X, y_trig)
    with torch.no_grad():
        model.stop_head.weight.copy_(w_s[None].to(model.stop_head.weight))
        model.stop_head.bias.fill_(b_s)
    finite = [v for v in T_star.values() if math.isfinite(v)]
    calib = dict(temperature=T, a0=a0, a1=a1, a0_default=a0_default, lam=lam,
                 distilled_head=dict(w=w_s.tolist(), b=b_s, train_acc=acc_s, pos_rate=float(y_stop.mean())),
                 trigger_head=dict(w=w_t.tolist(), b=b_t, train_acc=acc_t, pos_rate=float(y_trig.mean())),
                 n_items=len(rec.rows), n_steps=len(steps), T_star_finite=len(finite) / max(len(T_star), 1))
    return calib


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--init_from", default=None)
    ap.add_argument("--pool", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    cfg, out, log = setup(args.config, args.set, 3)
    table = load_table(cfg)
    model, table = make_model(cfg, table, args.init_from)
    model.eval()
    c = cfg.get("calibration", {})
    items = load_items(cfg, args.pool, cfg.get("eval", {}).get("families"), None, table, args.limit or c.get("limit", 0))
    builder = make_builder(cfg, table, train=False)
    lam = float(cfg.get("controller", {}).get("lam", c.get("lam", 0.05)))
    calib = calibrate(model, builder, items, table, lam, c.get("horizon", 30.0), c.get("max_steps", 24), log)
    json.dump(calib, open(out / "calib.json", "w"))
    log(stage=3, **{k: v for k, v in calib.items() if not k.endswith("_head")},
        distilled_acc=calib["distilled_head"]["train_acc"], trigger_acc=calib["trigger_head"]["train_acc"])
    finish(model, out, log, dict(stage=3, calib=str(out / "calib.json")))


if __name__ == "__main__":
    main()
