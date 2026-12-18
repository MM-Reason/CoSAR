"""SAVR-Bench evaluation runner: streams every member of every group under each query timing through a model and
an answer controller and writes one JSONL row per (member, timing).

Input ablations for the single-cue probes of benchmark step 4: --mute and --frames_only zero the audio,
--blank_frames and --audio_only replace the frames by black frames (audio kept); both together leave the question.
--random writes a uniform random answer at tau_q without a model (the random baseline).

python -m cosar.eval.savr --config configs/main/minicpmo45_cosar.yaml --pool test --out runs/.../pred_test.jsonl"""
import argparse
import json
import random
from pathlib import Path

from ..data.groups import load_groups, load_partition, render_meta
from ..data.media import FFmpegMedia, SyntheticMedia
from ..data.stream import StreamBuilder, build_items
from ..infer.algorithm1 import run_item
from ..infer.controllers import build_controller, controller_spec
from ..paths import BENCH_OUT, BENCH_RENDER, resolve
from ..utils.config import load_config
from ..utils.io import read_jsonl, write_jsonl


def build_media(cfg):
    d = cfg.get("data", {})
    s = cfg.get("stream", {})
    if d.get("media", "ffmpeg") == "synthetic":
        return SyntheticMedia(s.get("fps", 2.0), tuple(s.get("frame_hw", (16, 16))))
    return FFmpegMedia(d.get("video_dirs"), s.get("fps", 2.0), tuple(s.get("frame_hw", (224, 400))))


def bench_root(cfg):
    p = cfg.get("data", {}).get("bench_out")
    return resolve(p) if p else BENCH_OUT


def load_items(cfg, pool, families=None, timings=None, table=None, limit=0, shard=0, nshards=1, heldout=None, gshard=0,
               ngshards=1):
    groups = load_groups(bench_root(cfg), families=families, pools=[pool], heldout_classes=heldout,
                         layout=cfg.get("data", {}).get("bench_layout", "auto"))
    groups = groups[gshard::ngshards]
    s = cfg.get("stream", {})
    items = build_items(groups, table, timings, s.get("context_s", 60.0), s.get("max_wait_s", 20.0),
                        cfg.get("data", {}).get("paraphrase"), s.get("stream_form", True))
    items = items[shard::nshards]
    return items[:limit] if limit else items


def random_rows(items, seed=0):
    rng = random.Random(seed)
    for it in items:
        a = "ABCDEFGH"[rng.randrange(len(it.options))]
        yield dict(gid=it.gid, family=it.family, k=it.k, timing=it.timing, tau_q=it.tau_q, tau_ev=it.tau_ev, tau_arr=it.tau_arr,
                   answer_true=it.answer, answer_pred=a, tau=it.tau_q, correct=a == it.answer, onscreen=it.onscreen,
                   none_letter=it.none_letter, lag=it.lag, n_amb=it.n_amb, class_heldout=it.class_heldout,
                   probs=[1.0 / len(it.options)] * len(it.options), controller="random", clock="paused", mute=False, blank=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.sub=value")
    ap.add_argument("--pool", default="test")
    ap.add_argument("--families", default=None)
    ap.add_argument("--timings", default=None)
    ap.add_argument("--heldout", choices=["all", "only", "exclude"], default="all")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--frames_only", action="store_true")
    ap.add_argument("--blank_frames", action="store_true")
    ap.add_argument("--audio_only", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--first_member", action="store_true",
                    help="only member 0 of each group (frames-only probe: every member sees the same input)")
    ap.add_argument("--controller", default=None, help="controller tag (cosar.infer.controllers.CONTROLLER_TAGS) or JSON spec")
    ap.add_argument("--clock", choices=["paused", "real"], default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--gshard", type=int, default=0, help="keep every ngshards-th group (whole groups, for subsets)")
    ap.add_argument("--ngshards", type=int, default=1)
    ap.add_argument("--reason", type=int, default=0,
                    help="explicit reasoning budget in tokens at the answer step (0 = direct answer; Appendix results)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    mute = args.mute or args.frames_only
    blank = args.blank_frames or args.audio_only
    fams = args.families.split(",") if args.families else cfg.get("eval", {}).get("families")
    tims = args.timings.split(",") if args.timings else cfg.get("eval", {}).get("timings")
    heldout = dict(all=None, only=True, exclude=False)[args.heldout]
    from ..models.build import build_model, load_checkpoint, load_table
    table = load_table(cfg)
    items = load_items(cfg, args.pool, fams, tims, table, args.limit, args.shard, args.nshards, heldout, args.gshard,
                       args.ngshards)
    if args.first_member:
        items = [it for it in items if it.k == 0]
    out = Path(args.out)
    done = {(r["gid"], r["k"], r["timing"]) for r in read_jsonl(out)} if out.exists() else set()
    items = [it for it in items if (it.gid, it.k, it.timing) not in done]
    print(f"{len(items)} items to run ({len(done)} already in {out})", flush=True)
    if args.random:
        write_jsonl(out, random_rows(items), mode="a")
        return
    model, _ = build_model(cfg, table)
    ckpt = args.ckpt or cfg.get("eval", {}).get("ckpt")
    if ckpt:
        load_checkpoint(model, ckpt)
    model.eval()
    calib_path = args.calib or cfg.get("eval", {}).get("calib")
    calib = json.load(open(calib_path)) if calib_path else {}
    spec = controller_spec(args.controller, cfg.get("controller"))
    controller = build_controller(spec, calib, table)
    clock = args.clock or cfg.get("eval", {}).get("clock", "paused")
    builder = StreamBuilder(build_media(cfg), table, chunk_s=cfg.get("stream", {}).get("chunk_s", 0.5),
                            render_meta_fn=lambda g: render_meta(g, resolve(cfg.get("data", {}).get("render_root") or BENCH_RENDER)))
    for i, it in enumerate(items):
        row = run_item(model, builder, it, controller, calib, clock, cfg.get("eval", {}).get("speed", 1.0),
                       cfg.get("eval", {}).get("max_lag"), mute, blank, args.trace, reason=args.reason)
        row.update(method=cfg.get("name"), pool=args.pool, controller_spec=spec)
        write_jsonl(out, [row], mode="a")
        if i % 50 == 0:
            print(f"{i + 1}/{len(items)} {row['gid']} k={row['k']} {row['timing']} pred={row['answer_pred']} "
                  f"true={row['answer_true']} tau-tq={row['tau'] - row['tau_q']:.1f}", flush=True)


if __name__ == "__main__":
    main()
