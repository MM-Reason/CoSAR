"""Runs a model on an external benchmark through the same streaming session as SAVR-Bench (Tables ext_av, ext_gen).

Streaming benchmarks (ExtItem.tau_q set): the stream covers [tau_q - context_s, tau_q + max_wait_s] and the configured
answer controller decides when to answer. Offline benchmarks: the question is posed at the end of the clip; clips longer
than ext.max_dense_s are streamed as ext.n_sparse 0.5 s chunks spread uniformly over the clip at their true times, so
that hour-long videos (Video-MME) fit the context.

python -m cosar.eval.external_run --config configs/main/minicpmo45_cosar.yaml --benchmark dave \
    --root $R/data/external/dave --out runs/minicpmo45_cosar/ext/dave.jsonl"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from ..data.media import FFmpegMedia
from ..data.stream import StreamItem, chunk_stream
from ..infer.algorithm1 import run_item
from ..infer.controllers import build_controller, controller_spec
from ..paths import DATA_ROOT, FFMPEG
from ..utils.config import load_config
from ..utils.io import read_jsonl, write_jsonl
from .external import get_adapter


def duration(path):
    probe = FFMPEG.replace("ffmpeg", "ffprobe") if FFMPEG.endswith("ffmpeg") else "ffprobe"
    out = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


class ExtBuilder:
    """StreamBuilder interface (load, chunk_s) over one external video and an optional separate audio file."""

    def __init__(self, media, chunk_s=0.5, max_dense_s=180.0, n_sparse=120):
        self.media, self.chunk_s, self.max_dense_s, self.n_sparse = media, chunk_s, max_dense_s, n_sparse

    def _audio(self, ext, t0, t1):
        src = ext.audio or ext.video
        try:
            return self.media.audio(src, t0, t1)
        except subprocess.CalledProcessError:
            return np.zeros(int(round((t1 - t0) * 16000)), np.float32)

    def _dense(self, ext, t0, t1, mute, blank):
        fr, ft = self.media.frames(ext.video, t0, t1) if ext.video else (np.zeros((0, *self.media.hw, 3), np.uint8), np.zeros(0))
        if blank:
            fr = np.zeros_like(fr)
        au = np.zeros(int(round((t1 - t0) * 16000)), np.float32) if mute else self._audio(ext, t0, t1)
        return chunk_stream(fr, ft, au, t0, t1, self.chunk_s)

    def load(self, item, t_end=None, mute=False, blank=False, rng=None):
        ext = item.member
        t0, t1 = item.t_start, item.t_end if t_end is None else t_end
        if ext.tau_q is not None or t1 - t0 <= self.max_dense_s:
            return self._dense(ext, t0, t1, mute, blank), []
        starts = np.linspace(t0, t1 - self.chunk_s, self.n_sparse)
        starts = np.round(starts / self.chunk_s) * self.chunk_s
        out = []
        for s in np.unique(starts):
            out += self._dense(ext, float(s), float(s) + self.chunk_s, mute, blank)
        return out, []


def to_stream_item(ext, cfg, dur):
    s = cfg.get("stream", {})
    c = s.get("chunk_s", 0.5)
    tev = None
    if ext.tau_q is not None:
        tq = float(ext.tau_q)
        tev = float(ext.tau_ev) if ext.tau_ev is not None else tq
        t0, t1 = max(0.0, tq - s.get("context_s", 60.0)), min(dur, max(tq, tev) + s.get("max_wait_s", 20.0))
    else:
        c0, c1 = ext.clip if ext.clip else (0.0, dur)
        t0, t1 = float(c0), min(float(c1), dur)
        tq = t1
    t1 = t0 + max(1, int((t1 - t0) / c + 1e-6)) * c
    tq = min(tq, t1)
    return StreamItem(gid=f"{ext.benchmark}:{ext.item_id}", family=ext.benchmark, k=0, timing="ext", tau_q=tq,
                      question=ext.question, options=list(ext.options), answer=ext.answer,
                      tau_ev=min(tev, t1) if tev is not None else tq, t_start=t0,
                      t_end=t1, anchor_modality="visual", anchor_onset=tq, anchor_type=-1, tau_arr=tq,
                      member=ext, complete_at_query=ext.tau_q is None)


def check(items, name):
    """Dry run before downloading weights or holding a GPU: counts per task, missing media, answer letters."""
    from collections import Counter
    n_vid = sum(1 for it in items if it.video and Path(it.video).exists())
    n_aud = sum(1 for it in items if it.audio and not Path(it.audio).exists())
    bad = sum(1 for it in items if it.options and it.answer not in set("ABCDEFGHIJ"[: len(it.options)]))
    print(json.dumps(dict(benchmark=name, items=len(items), with_video=n_vid, missing_video=len(items) - n_vid,
                          missing_audio=n_aud, open_ended=sum(not it.options for it in items),
                          answer_not_in_options=bad, tasks=Counter(it.task for it in items)), indent=1))
    for it in items[:3]:
        print(it.to_json()[:600])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--controller", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--mute", action="store_true", help="zero the audio (audio-necessity rate, Fig. diag_audio)")
    ap.add_argument("--gen_tokens", type=int, default=128, help="answer length for open-ended items")
    ap.add_argument("--check", action="store_true", help="only list items and missing media; no model is loaded")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    adapter = get_adapter(args.benchmark)
    root = Path(args.root) if args.root else DATA_ROOT / "external" / args.benchmark
    items = list(adapter.items(root, args.split))[args.shard::args.nshards]
    items = items[: args.limit] if args.limit else items
    if args.check:
        return check(items, args.benchmark)
    if not args.out:
        ap.error("--out is required unless --check")
    out = Path(args.out)
    done = {r["item_id"] for r in read_jsonl(out)} if out.exists() else set()
    items = [it for it in items if it.item_id not in done]
    print(f"{args.benchmark}: {len(items)} items to run ({len(done)} done)", flush=True)
    from ..models.build import build_model, load_checkpoint, load_table
    table = load_table(cfg)
    model, _ = build_model(cfg, table)
    ckpt = args.ckpt or cfg.get("eval", {}).get("ckpt")
    if ckpt:
        load_checkpoint(model, ckpt)
    model.eval()
    calib_path = args.calib or cfg.get("eval", {}).get("calib")
    calib = json.load(open(calib_path)) if calib_path else {}
    streaming_spec = controller_spec(args.controller, cfg.get("controller"))
    if adapter.open_ended and streaming_spec.get("type") == "cha":
        # CHA reads option probabilities; on open-ended questions its distilled stop head decides the answer time
        streaming_spec = {"type": "distilled"}
    offline = build_controller({"type": "immediate"}, calib, table)
    streaming = build_controller(streaming_spec, calib, table)
    s, e = cfg.get("stream", {}), cfg.get("ext", {})
    media = FFmpegMedia([], s.get("fps", 2.0), tuple(s.get("frame_hw", (224, 400))))
    builder = ExtBuilder(media, s.get("chunk_s", 0.5), e.get("max_dense_s", 180.0), e.get("n_sparse", 120))
    for i, ext in enumerate(items):
        if not ext.options and not adapter.open_ended:
            continue
        if not ext.video or not Path(ext.video).exists():
            print(f"skip {ext.item_id}: video missing", flush=True)
            continue
        dur = duration(ext.video)
        it = to_stream_item(ext, cfg, dur)
        ctrl = streaming if ext.tau_q is not None else offline
        r = run_item(model, builder, it, ctrl, calib, "paused", mute=args.mute,
                     record=ext.tau_q is not None and ctrl.name.startswith("cha"), gen_tokens=args.gen_tokens)
        row = dict(benchmark=ext.benchmark, item_id=ext.item_id, task=ext.task, answer_true=ext.answer,
                   answer_pred=r["answer_pred"], score=adapter.score(ext, r["answer_pred"]), tau_q=it.tau_q,
                   tau_ev=it.tau_ev, tau=r["tau"], conf=r["conf"], controller=ctrl.name, method=cfg.get("name"),
                   mute=args.mute, meta=ext.meta)
        if adapter.open_ended:
            row["question"] = ext.question
        write_jsonl(out, [row], mode="a")
        if i % 50 == 0:
            print(f"{i + 1}/{len(items)} {ext.item_id} pred={row['answer_pred']} true={ext.answer}", flush=True)
    rows = read_jsonl(out)
    summary = adapter.aggregate(rows)
    json.dump(summary, open(out.with_suffix(".summary.json"), "w"), indent=1)
    print(json.dumps(summary)[:500])


if __name__ == "__main__":
    main()
