"""Bridge between SAVR-Bench and the external streaming baselines (VideoLLM-online, Dispider; Table main, row "best
streaming baseline").

export: renders one clip per item over [t_start, t_end] with the member's inserted sounds mixed into the audio track
        (the same mix as the CoSAR stream), and writes the request JSONL that videollm_online.py / dispider.py read.
        With FFmpeg media the video track is re-encoded from the source file at its native frame rate; with synthetic
        media it is encoded from the stream frames.
merge:  joins the baseline output rows with the item metadata and writes rows in the format of cosar.eval.savr, so that
        cosar.eval.score and cosar.analysis read them unchanged.

python -m cosar.baselines.streaming_external.savr_io export --config configs/main/minicpmo45_zeroshot.yaml --pool test \
    --clips $R/savr/clips_test --out runs/streaming/requests_test.jsonl
python -m cosar.baselines.streaming_external.savr_io merge --config configs/main/minicpmo45_zeroshot.yaml --pool test \
    --preds runs/streaming/videollm_online_test.jsonl --out runs/videollm_online/eval/test/native.jsonl"""
import argparse
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from ...data.media import SR, FFmpegMedia
from ...data.stream import StreamBuilder
from ...eval.savr import build_media, load_items
from ...models.build import load_table
from ...paths import FFMPEG
from ...utils.config import load_config
from ...utils.io import read_jsonl, write_jsonl


@lru_cache(1)
def vcodec():
    enc = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"] if " libx264 " in enc else ["-c:v", "mpeg4", "-q:v", "3"]


def rid_of(it):
    return f"{it.gid}__{it.k}__{it.timing}"


def render(builder, it, out):
    t0, t1 = it.t_start, it.t_end
    au = builder.member_audio(it, t0, t1, None)
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "a.wav"
        sf.write(wav, au, SR)
        media = builder.media
        if isinstance(media, FFmpegMedia):
            src = ["-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(media.path(it.group.video_id))]
            subprocess.run([FFMPEG, "-y", "-v", "error", *src, "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
                            *vcodec(), "-c:a", "aac", "-shortest", str(out)],
                           check=True)
            return
        fr, _ = media.frames(it.group.video_id, t0, t1)
        h, w = fr.shape[1:3]
        cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(media.fps),
               "-i", "-", "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", *vcodec(), "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", str(out)]
        subprocess.run(cmd, input=np.ascontiguousarray(fr).tobytes(), check=True)


def export(cfg, pool, clips, out, families=None, timings=None, limit=0):
    table = load_table(cfg)
    items = load_items(cfg, pool, families, timings, table, limit=limit)
    builder = StreamBuilder(build_media(cfg), table, chunk_s=cfg.get("stream", {}).get("chunk_s", 0.5))
    clips = Path(clips)
    clips.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, it in enumerate(items):
        mp4 = clips / f"{rid_of(it).replace('/', '_')}.mp4"
        if not mp4.exists():
            render(builder, it, mp4)
        rows.append(dict(rid=rid_of(it), video=str(mp4), clip_t0=it.t_start, tau_q=it.tau_q, question=it.question,
                         options=list(it.options), max_wait_s=it.t_end - it.tau_q, gid=it.gid, k=it.k, timing=it.timing))
        if i % 200 == 0:
            print(f"{i + 1}/{len(items)}", flush=True)
    write_jsonl(out, rows)
    return rows


def merge(cfg, pool, preds, out, method):
    items = {rid_of(it): it for it in load_items(cfg, pool, None, None, load_table(cfg))}
    rows = []
    for p in read_jsonl(preds):
        it = items.get(p["rid"])
        if it is None:
            continue
        a = p.get("answer_pred") or ""
        rows.append(dict(gid=it.gid, family=it.family, k=it.k, timing=it.timing, tau_q=it.tau_q, tau_ev=it.tau_ev,
                         tau_arr=it.tau_arr, answer_true=it.answer, answer_pred=a, tau=p["tau"], correct=a == it.answer,
                         onscreen=it.onscreen, none_letter=it.none_letter, lag=it.lag, n_amb=it.n_amb,
                         nearest_is_wrong=getattr(it.member, "nearest_is_wrong", None), class_heldout=it.class_heldout,
                         complete_at_query=it.complete_at_query, conf=None, probs=None, controller="native",
                         clock="paused", mute=False, blank=False, method=method or p.get("method"),
                         responded=p.get("responded"), raw_response=p.get("raw_response")))
    write_jsonl(out, rows)
    print(f"merged {len(rows)} of {len(items)} items into {out}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "merge"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--pool", default="test")
    ap.add_argument("--families", default=None)
    ap.add_argument("--timings", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--preds", default=None)
    ap.add_argument("--method", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.cmd == "export":
        export(cfg, args.pool, args.clips, args.out, args.families.split(",") if args.families else None,
               args.timings.split(",") if args.timings else None, args.limit)
    else:
        merge(cfg, args.pool, args.preds, args.out, args.method)


if __name__ == "__main__":
    main()
