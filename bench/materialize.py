"""Build the playable clip of one member of a rendered group: video cut from the per-video proxy, audio = base track
plus the assets at the recorded insertion times and gains (bench/step2_render.py meta.json), renormalised as there.
Usage: python materialize.py <render_dir>/<gid> <k> <out.mp4> [--proxy_dir data/videos_lowres]"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step2_render import FFMPEG, SR, prep, read_wav, write_wav  # noqa: E402


def base_track(gdir, meta, proxy_dir):
    if (gdir / "base.wav").exists():
        return read_wav(gdir / "base.wav")
    v = meta["video"]
    src = [proxy_dir / f"{v['video_id']}{e}" for e in (".mkv", ".mp4") if (proxy_dir / f"{v['video_id']}{e}").exists()][0]
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "b.wav"
        subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{v['c0']:.3f}", "-t", f"{v['c1'] - v['c0']:.3f}",
                        "-i", str(src), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SR), str(f)], check=True, capture_output=True)
        return read_wav(f)


def mix(gdir, k, proxy_dir):
    meta = json.load(open(gdir / "meta.json"))
    m = meta["members"][k]
    y = base_track(gdir, meta, proxy_dir)
    n_assets = 1 + len(list(gdir.glob("asset[0-9]*.wav")))
    snds = [prep(read_wav(gdir / ("asset.wav" if i == 0 else f"asset{i}.wav")))[0] for i in range(n_assets)]
    for ins in m.get("inserts") or [dict(a=0, t_rel=m["t_insert_rel"], gain=m["gain"])]:
        i0 = int(round(ins["t_rel"] * SR))
        seg = snds[ins["a"]][: max(0, min(len(snds[ins["a"]]), len(y) - i0))] * ins["gain"]
        y[i0:i0 + len(seg)] += seg
    peak = float(np.abs(y).max())
    return y * (0.99 / peak) if peak > 0.99 else y, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gdir", type=Path)
    ap.add_argument("k", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--proxy_dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/videos_lowres")
    args = ap.parse_args()
    y, meta = mix(args.gdir, args.k, args.proxy_dir)
    v = meta["video"]
    src = [args.proxy_dir / f"{v['video_id']}{e}" for e in (".mkv", ".mp4") if (args.proxy_dir / f"{v['video_id']}{e}").exists()][0]
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        write_wav(wav, y)
        p = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{v['c0']:.3f}", "-t", f"{v['c1'] - v['c0']:.3f}",
                            "-i", str(src), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "h264_videotoolbox", "-b:v", "900k", "-c:a", "aac", "-b:a", "96k", "-shortest",
                            "-movflags", "+faststart", str(args.out)], capture_output=True, text=True)
    sys.exit(p.stderr if p.returncode else 0)


if __name__ == "__main__":
    main()
