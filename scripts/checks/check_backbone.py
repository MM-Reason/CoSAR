"""GPU check of a backbone wrapper before any experiment (run once per backbone on a GPU node).

  1. incremental streaming (chunk by chunk with the cache, readout cropped) gives the same answer log-probabilities as
     one teacher-forced pass over the same sequence
  2. with CPA on, prior form 'none' and no null slot, the 'cosar' attention path reproduces plain attention
  3. token bookkeeping: modality counts, timestamps increasing within modality, positions, audio token duration
  4. per-chunk latency and peak memory

python scripts/checks/check_backbone.py --config configs/main/minicpmo45_cosar.yaml [--item_from_pool dev]"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cosar.eval.savr import build_media, load_items  # noqa: E402
from cosar.models.build import build_model, load_table  # noqa: E402
from cosar.models.session import Session, training_sequence  # noqa: E402
from cosar.utils.config import load_config  # noqa: E402
from cosar.data.stream import StreamBuilder  # noqa: E402


def stream_logp(model, chunks, item):
    sess = Session(model, record=True)
    sess.start(item.t_start)
    for ch in chunks:
        sess.append_chunk(ch)
    sess.ask(item.question, item.options, item.tau_q)
    return sess.readout(len(item.options))["logp"], sess


def full_logp(model, chunks, item):
    seq, _, _ = training_sequence(model.bb, chunks, item, chunks[-1].t1 + 1e-3, "")
    model.new_sequence(record=False)
    with torch.no_grad():
        h, _, _, _ = model.forward_segment(seq, None)
    lg = model.bb.logits(h[-1:]).float()[0][model.bb.option_ids(len(item.options))]
    return torch.log_softmax(lg, -1), seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--item_from_pool", default="dev")
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    table = load_table(cfg)
    items = load_items(cfg, args.item_from_pool, None, ["retrospective"], table, limit=1)
    it = items[0]
    it.t_start = max(it.t_start, it.tau_q - args.seconds)
    builder = StreamBuilder(build_media(cfg), table, chunk_s=0.5)
    chunks, _ = builder.load(it, t_end=it.tau_q)
    report = {}

    model, _ = build_model(cfg, table)
    model.eval()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.time()
    lp_s, sess = stream_logp(model, chunks, it)
    report["stream_s_per_chunk"] = (time.time() - t0) / max(len(chunks), 1)
    lp_f, seq = full_logp(model, chunks, it)
    report["max_abs_diff_stream_vs_full"] = float((lp_s - lp_f).abs().max())
    m = seq.modality
    report["tokens"] = dict(total=len(seq), text=int((m == 0).sum()), visual=int((m == 1).sum()), audio=int((m == 2).sum()))
    report["audio_token_s"] = getattr(model.bb, "audio_token_s", None)
    for mod in (1, 2):
        t = seq.time[m == mod]
        report[f"time_monotone_mod{mod}"] = bool((t[1:] >= t[:-1] - 1e-6).all()) if len(t) > 1 else None
    report["eta_rows_recorded"] = len(sess.m.ctx.eta_rows)
    if torch.cuda.is_available():
        report["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30

    form, null = model.prior.form, model.ctx.null_slot
    model.prior.form, model.ctx.null_slot = "none", False
    a, _ = full_logp(model, chunks, it)
    mods = model.bb.attention_modules()
    tags = {i: getattr(mods[i], "_cosar", None) for i in model.cpa_layers}
    for i in tags:
        mods[i]._cosar = None
    b, _ = full_logp(model, chunks, it)
    for i, tg in tags.items():
        mods[i]._cosar = tg
    model.prior.form, model.ctx.null_slot = form, null
    report["max_abs_diff_cpa_none_vs_plain"] = float((a - b).abs().max())
    report["pass"] = report["max_abs_diff_stream_vs_full"] < 5e-2 and report["max_abs_diff_cpa_none_vs_plain"] < 5e-2
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
