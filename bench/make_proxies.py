"""Per-video proxies for rendering long clips locally: one pass over each public EPIC video (HTTP, no copy of the
source is kept) into bench/proxies/<split>/<video_id>.mkv with 640 px, 15 fps H.264 video (keyframe every 2 s) and
16 kHz mono 16-bit PCM audio (lossless after resampling, so inserted and base audio go through the same chain as
before). Writes to a .part file and renames on success; skips videos already done; stops on a connection reset."""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from step2_render import FFMPEG, urls  # noqa: E402

FFPROBE = str(Path(FFMPEG).with_name("ffprobe"))


def duration(p):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return -1.0


def proxy(vid, out_dir, expect):
    out = out_dir / f"{vid}.mkv"
    if out.exists():
        return vid, "skip", 0.0
    part = out_dir / f"{vid}.part.mkv"
    t0 = time.time()
    err = ""
    for u in urls(vid):
        p = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-hwaccel", "videotoolbox", "-i", u,
                            "-map", "0:v:0", "-vf", "scale=640:-2,fps=15", "-c:v", "h264_videotoolbox", "-b:v", "900k",
                            "-g", "30", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(part)],
                           capture_output=True, text=True)
        if p.returncode == 0:
            break
        err = p.stderr.strip()[:160]
        if "404" not in err:
            return vid, "FAIL " + err, time.time() - t0
    else:
        return vid, "FAIL " + err, time.time() - t0
    d = duration(part)
    if expect and abs(d - expect) > 2.0:
        return vid, f"FAIL duration {d:.1f} vs {expect:.1f}", time.time() - t0
    part.rename(out)
    return vid, f"ok {d:.0f}s", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--groups_dir", type=Path, default=ROOT / "bench/out/v2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "coupling_estimation"))
    import coupling_lib as L
    _, _, dur, _, _ = L.load(ROOT / "data/raw")
    vids = set()
    for f in args.groups_dir.glob(f"*_groups_{args.split}.jsonl"):
        for line in open(f):
            g = json.loads(line)
            vids.add(g["video_id"])
            vids.update(a["video_id"] for a in g["assets"])
    vids = sorted(vids)[: args.limit or None]
    out_dir = ROOT / "bench/proxies" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(vids)} videos, {sum(dur[v] for v in vids) / 3600:.1f} h", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for vid, st, sec in ex.map(lambda v: proxy(v, out_dir, float(dur[v])), vids):
            print(vid, st, f"{sec:.0f}s wall", flush=True)
            if "Connection reset" in st:
                sys.exit("connection reset; stopped")


if __name__ == "__main__":
    main()
