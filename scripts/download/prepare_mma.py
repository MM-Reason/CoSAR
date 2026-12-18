"""MMA-Bench media. The benchmark releases only AudioSet references (YouTube id, start, end); this script cuts every
distinct source of mma_bench_va_alignment.jsonl (658 clips of at most 10 s) to sources/<ytid>_<start>.mp4,
center-cropped to 504x504 as in the MMA-Bench README, with 16 kHz mono audio. A misaligned item reads frames from its
visual source and audio from its audio source (cosar/eval/external/mmabench.py), so no swapped files are written.
Videos that are no longer available are listed in missing_sources.txt; their items are skipped and counted.

python scripts/download/prepare_mma.py --root $R/data/external/mmabench [--workers 4] [--cookies cookies.txt]"""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sources(path):
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        for s in (r["visual_source"], r["audio_source"]):
            if s.get("ytid") and s.get("start") is not None:
                out[f"{s['ytid']}_{int(float(s['start']))}"] = (s["ytid"], float(s["start"]), float(s["end"]))
    return out


def cut(stem, ytid, t0, t1, dst_dir, cookies=None, ffmpeg="ffmpeg"):
    dst = dst_dir / f"{stem}.mp4"
    if dst.exists():
        return stem, "ok"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["yt-dlp", "-q", "--no-warnings", "-f", "bv*[height<=720]+ba/b[height<=720]/b", "--download-sections",
               f"*{t0}-{t1}", "--force-keyframes-at-cuts", "-o", f"{tmp}/raw.%(ext)s",
               f"https://www.youtube.com/watch?v={ytid}"]
        if cookies:
            cmd[1:1] = ["--cookies", cookies]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            return stem, "unavailable"
        raw = next(Path(tmp).glob("raw.*"), None)
        if raw is None:
            return stem, "unavailable"
        p = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(raw), "-t", f"{t1 - t0:.3f}",
                            "-vf", "crop='min(iw,ih)':'min(iw,ih)',scale=504:504", "-r", "25", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "23", "-ac", "1", "-ar", "16000", "-c:a", "aac",
                            str(dst)], capture_output=True)
        return stem, "ok" if p.returncode == 0 else "ffmpeg_failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cookies", default=None, help="cookies.txt for yt-dlp if the server is asked to sign in")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    root = Path(args.root)
    src = sources(root / "mma_bench_va_alignment.jsonl")
    (root / "sources").mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda kv: cut(kv[0], *kv[1], root / "sources", args.cookies, args.ffmpeg), src.items()))
    bad = sorted(s for s, st in res if st != "ok")
    (root / "missing_sources.txt").write_text("\n".join(bad) + ("\n" if bad else ""))
    print(f"{len(src) - len(bad)}/{len(src)} sources ready; {len(bad)} missing (missing_sources.txt)")


if __name__ == "__main__":
    main()
