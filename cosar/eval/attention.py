"""Attention statistics from streamed items (paused clock, question at tau_q, readout at max(tau_q, tau_ev)):

  --mode heads     per-layer, per-head attention mass of audio and visual queries on in-window keys of the other
                   modality, on dev items of the zero-shot backbone; writes {"mass": {layer: [H]}, "ranking": {layer:
                   [heads by mass]}} for cpa.head_index_file
  --mode analysis  runs/<name>/attn/<pool>.npz for RQ2 and RQ3: layer_audio_share (items x layers), the lag profile of
                   the binding posterior of audio tokens over visual keys, eta_null at inserted-sound tokens with the
                   off-screen label, learned kernels and K-hat kernels

python -m cosar.eval.attention --config configs/main/minicpmo45_zeroshot.yaml --mode heads --pool dev --limit 200 \
    --out artifacts/heads/minicpmo45.json"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..coupling.kernels import EDGES
from ..data.stream import StreamBuilder
from ..models.build import build_model, load_checkpoint, load_table
from ..models.prior import AUDIO, VISUAL
from ..models.session import Session
from ..utils.config import load_config
from .savr import build_media, load_items


def stream_to_readout(model, builder, item, record):
    t_end = max(item.tau_q, item.tau_ev) + 0.5
    chunks, _ = builder.load(item, t_end=min(t_end, item.t_end))
    sess = Session(model, record=record)
    sess.start(item.t_start)
    asked = False
    for ch in chunks:
        sess.append_chunk(ch)
        if not asked and ch.t1 > item.tau_q - 1e-6:
            sess.ask(item.question, item.options, item.tau_q)
            asked = True
    if not asked:
        sess.ask(item.question, item.options, item.tau_q)
    return sess


@torch.no_grad()
def head_mass(model, builder, items):
    mods = model.bb.attention_modules()
    probes = [dict(ctx=model.ctx, cross=[]) for _ in mods]
    for m, p in zip(mods, probes):
        m._probe = p
    try:
        for it in items:
            stream_to_readout(model, builder, it, record=False)
    finally:
        for m in mods:
            m._probe = None
    mass = {str(i): torch.stack(p["cross"]).mean(0).tolist() for i, p in enumerate(probes) if p["cross"]}
    ranking = {k: [int(h) for h in np.argsort(v)[::-1]] for k, v in mass.items()}
    return dict(mass=mass, ranking=ranking, n_items=len(items))


@torch.no_grad()
def analysis(model, builder, items):
    mods = model.bb.attention_modules()
    shares, lag_mass, eta0, off = [], np.zeros(len(EDGES) - 1), [], []
    for it in items:
        probes = [dict(ctx=model.ctx, audio_share=[]) for _ in mods]
        for m, p in zip(mods, probes):
            m._probe = p
        try:
            sess = stream_to_readout(model, builder, it, record=True)
            sess.readout(len(it.options))
        finally:
            for m in mods:
                m._probe = None
        shares.append([p["audio_share"][-1] if p["audio_share"] else np.nan for p in probes])
        ctx = model.ctx
        for i, (idx, val) in ctx.eta_rows.items():
            if int(ctx.modality[i]) != AUDIO:
                continue
            lags = (ctx.time[i] - ctx.time[idx]).cpu().numpy()
            k = np.clip(np.searchsorted(EDGES, lags, side="right") - 1, 0, len(lag_mass) - 1)
            np.add.at(lag_mass, k, val.numpy())
        if it.onscreen is not None and it.member is not None and it.member.inserts:
            t_ins = it.member.inserts[0].t
            sel = (ctx.modality == AUDIO) & (ctx.time >= t_ins) & (ctx.time <= t_ins + 0.5)
            n = min(len(ctx.eta_null), len(sel))
            en = ctx.eta_null[:n][sel[:n].to(ctx.eta_null.device)]
            if len(en) and not torch.isnan(en).all():
                eta0.append(float(torch.nanmean(en.float())))
                off.append(float(it.onscreen is False))
    return dict(layer_audio_share=np.array(shares, float), lag_profile_bins=EDGES, lag_profile_mass=lag_mass,
                eta_null=np.array(eta0), offscreen_label=np.array(off),
                kernels=model.prior.kernels().detach().cpu().numpy(), kernels_hat=model.prior.psi_hat.cpu().numpy())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--mode", choices=["heads", "analysis"], required=True)
    ap.add_argument("--pool", default="dev")
    ap.add_argument("--families", default=None)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    table = load_table(cfg)
    items = load_items(cfg, args.pool, args.families.split(",") if args.families else None, ["retrospective"], table)
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.permutation(len(items))[: args.limit]]
    model, _ = build_model(cfg, table)
    if args.ckpt:
        load_checkpoint(model, args.ckpt)
    model.eval()
    builder = StreamBuilder(build_media(cfg), table, chunk_s=cfg.get("stream", {}).get("chunk_s", 0.5))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "heads":
        res = head_mass(model, builder, items)
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps({k: v[:4] for k, v in res["ranking"].items()}))
    else:
        res = analysis(model, builder, items)
        np.savez(out, **res)
        print({k: np.shape(v) for k, v in res.items()})


if __name__ == "__main__":
    main()
