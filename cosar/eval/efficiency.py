"""Efficiency under the real-clock protocol (RQ6, Table efficiency): per-step latency (append of one 0.5 s chunk, and
append + readout + controller after the query), peak memory, token throughput, real-time factor (compute time over
stream time) and the parameters CoSAR adds to the backbone.

python -m cosar.eval.efficiency --config configs/main/minicpmo45_cosar.yaml --ckpt ... --calib ... \
    --out runs/minicpmo45_cosar/efficiency.json"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..data.stream import StreamBuilder
from ..infer.controllers import StepView, build_controller, controller_spec
from ..models.build import build_model, load_checkpoint, load_table
from ..models.session import Session
from ..utils.config import load_config
from .savr import build_media, load_items


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def measure(model, builder, items, controller, calib):
    t_append, t_step, n_tok, stream_s = [], [], 0, 0.0
    for it in items:
        chunks, _ = builder.load(it)
        controller.reset(it)
        sess = Session(model, record=True)
        sess.start(it.t_start)
        asked = False
        for i, ch in enumerate(chunks):
            sync()
            t0 = time.perf_counter()
            n0 = len(sess)
            sess.append_chunk(ch)
            if not asked and ch.t1 > it.tau_q - 1e-6:
                sess.ask(it.question, it.options, it.tau_q)
                asked = True
            if asked:
                read = sess.readout(len(it.options))
                controller.decide(StepView(ch.t1, it, sess, read, calib, i == len(chunks) - 1))
            sync()
            dt = time.perf_counter() - t0
            (t_step if asked else t_append).append(dt)
            n_tok += len(sess) - n0
            stream_s += ch.t1 - ch.t0
    total = sum(t_append) + sum(t_step)
    return dict(per_chunk_append_ms=1e3 * float(np.mean(t_append)) if t_append else None,
                per_step_latency_ms=1e3 * float(np.mean(t_step)) if t_step else None,
                p95_step_latency_ms=1e3 * float(np.percentile(t_step, 95)) if t_step else None,
                throughput_tok_s=n_tok / max(total, 1e-9), rtf=total / max(stream_s, 1e-9),
                peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None,
                extra_params=model.extra_parameters(), n_items=len(items))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--controller", default=None)
    ap.add_argument("--pool", default="test")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    table = load_table(cfg)
    items = load_items(cfg, args.pool, None, ["forward"], table, limit=args.limit)
    model, _ = build_model(cfg, table)
    if args.ckpt:
        load_checkpoint(model, args.ckpt)
    model.eval()
    calib = json.load(open(args.calib)) if args.calib else {}
    ctrl = build_controller(controller_spec(args.controller, cfg.get("controller")), calib, table)
    builder = StreamBuilder(build_media(cfg), table, chunk_s=cfg.get("stream", {}).get("chunk_s", 0.5))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    res = dict(measure(model, builder, items, ctrl, calib), method=cfg.get("name"), controller=ctrl.name,
               backbone_params=sum(p.numel() for p in model.bb.parameters()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
