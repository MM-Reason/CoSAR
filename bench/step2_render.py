"""Render the audio of every member of a group from step2_groups_f1.py.
Per group: the clip [c0, c1] is cut from the public EPIC video by range reads into a silent 640x360 15 fps video and a
16 kHz mono base track; the EPIC-Sounds asset (another participant, same class) is cut to 16 kHz mono. Each member
track is the base track plus the asset at t_insert, with 10 ms fades and a gain that sets the asset RMS to the 90th
percentile of 50 ms frame RMS of the base track, jittered by U(-3, +1) dB. No reverberation matching yet (assets are
recorded with the same head-mounted camera type in other kitchens). Writes bench/render/<gid>/{video.mp4, base.wav,
asset.wav, m<k>.wav, meta.json}; with --mux also m<k>.mp4 for review. With --base_only the member tracks are not
written (training split): meta.json keeps insertion times and gains, and the data loader mixes base and asset."""
import argparse
import json
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = os.environ.get("COSAR_FFMPEG", "ffmpeg")
BASE100 = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"
BASE55 = "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d"
SR = 16000


def urls(vid):
    p = vid[:3]
    return [f"{BASE100}/{p}/videos/{vid}.MP4", f"{BASE55}/videos/train/{p}/{vid}.MP4", f"{BASE55}/videos/test/{p}/{vid}.MP4"]


def ff(args_for_url, vid):
    err = ""
    for u in urls(vid):
        p = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y"] + args_for_url(u), capture_output=True, text=True)
        if p.returncode == 0:
            return True, ""
        err = p.stderr.strip()[:160]
        if "404" not in err:
            break
    return False, err


def read_wav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(p, x):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def frame_rms(x, n=800):
    k = len(x) // n
    return np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12)


def cut(vid, start, dur, out_args, proxy_dir):
    """Cut [start, start + dur] of a source video: from a local proxy (<proxy_dir>/<vid>.mkv, 640 px, 15 fps, 16 kHz
    mono; .mkv or .mp4) when one exists, otherwise by range reads of the public EPIC video."""
    found = [proxy_dir / f"{vid}{ext}" for ext in (".mkv", ".mp4")] if proxy_dir is not None else []
    found = [f for f in found if f.exists()]
    if found:
        p = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                            "-i", str(found[0])] + out_args, capture_output=True, text=True)
        return p.returncode == 0, p.stderr.strip()[:160]
    return ff(lambda u: ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", u] + out_args, vid)


def prep(snd):
    fade = int(0.01 * SR)
    ramp = np.ones(len(snd))
    ramp[:fade] = np.linspace(0, 1, fade)
    ramp[-fade:] = np.linspace(1, 0, fade)
    snd = snd * ramp
    act = frame_rms(snd)
    return snd, float(np.sqrt((act[act >= np.percentile(act, 50)] ** 2).mean()))


def render(g, out_root, mux, seed, base_only=False, proxy_dir=None, no_video=False, meta_only=False):
    """F1 v1 groups carry one "asset" and one "t_insert" per member; groups from step2_groups.py carry a list of
    "assets" and per member a list of "inserts" ({a: asset index, t: onset}). Each insertion gets its own gain.
    With no_video, video.mp4 is not written: the clip is cut from the proxy when needed (bench/materialize.py).
    With meta_only (implies base_only and no_video), only meta.json and the asset wavs are kept; base.wav is deleted
    after the gains are computed and is cut again from the proxy by bench/materialize.py."""
    if meta_only:
        base_only = no_video = True
    d = out_root / g["gid"]
    d.mkdir(parents=True, exist_ok=True)
    if (d / "meta.json").exists():
        return g["gid"], "skip"
    c0, c1 = g["clip"]
    vargs = [] if no_video else ["-map", "0:v:0", "-vf", "scale=640:-2,fps=15", "-c:v", "h264_videotoolbox", "-b:v", "900k",
                                 "-an", "-movflags", "+faststart", str(d / "video.mp4")]
    ok, err = cut(g["video_id"], c0, c1 - c0, vargs + ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SR), str(d / "base.wav")],
                  proxy_dir)
    if not ok:
        return g["gid"], "base FAIL " + err
    assets = g.get("assets") or [g["asset"]]
    snds = []
    for ai, a in enumerate(assets):
        f = d / ("asset.wav" if ai == 0 else f"asset{ai}.wav")
        ok, err = cut(a["video_id"], max(0.0, a["s"] - 0.05), a["e"] - a["s"] + 0.1,
                      ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SR), str(f)], proxy_dir)
        if not ok:
            return g["gid"], "asset FAIL " + err
        snds.append(prep(read_wav(f)))
    base = read_wav(d / "base.wav")
    rng = np.random.default_rng(seed)
    ref = float(np.percentile(frame_rms(base), 90))
    meta = dict(gid=g["gid"], ref_rms=ref, asset_rms=[r for _, r in snds] if "assets" in g else snds[0][1], members=[])
    if no_video:
        meta["video"] = dict(video_id=g["video_id"], c0=c0, c1=c1)
    for k, m in enumerate(g["members"]):
        inserts = m.get("inserts") or [dict(a=0, t=m["t_insert"])]
        y = base.copy()
        info = []
        for ins in inserts:
            snd, s_rms = snds[ins["a"]]
            gain_db = float(rng.uniform(-3, 1))
            gain = ref / max(s_rms, 1e-6) * 10 ** (gain_db / 20)
            i0 = int(round((ins["t"] - c0) * SR))
            seg = snd[: max(0, min(len(snd), len(y) - i0))] * gain
            y[i0:i0 + len(seg)] += seg
            info.append(dict(a=ins["a"], t_rel=round(ins["t"] - c0, 3), gain_db=round(gain_db, 2), gain=round(gain, 4)))
        peak = float(np.abs(y).max())
        if peak > 0.99:
            y *= 0.99 / peak
        if not base_only:
            write_wav(d / f"m{k}.wav", y)
        if mux and not base_only and not no_video:
            subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-i", str(d / "video.mp4"), "-i", str(d / f"m{k}.wav"),
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", str(d / f"m{k}.mp4")], capture_output=True)
        if "inserts" in m:
            meta["members"].append(dict(k=k, label=m["label"], answer=m["answer"], inserts=info, renorm=peak > 0.99))
        else:
            meta["members"].append(dict(k=k, label=m["label"], answer=m["answer"], t_insert_rel=info[0]["t_rel"],
                                        gain_db=info[0]["gain_db"], gain=info[0]["gain"], renorm=peak > 0.99))
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    if meta_only:
        (d / "base.wav").unlink()
    return g["gid"], "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "bench/render")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mux", action="store_true")
    ap.add_argument("--base_only", action="store_true")
    ap.add_argument("--proxy_dir", type=Path, default=None)
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--meta_only", action="store_true")
    args = ap.parse_args()
    gs = [json.loads(l) for l in open(args.groups)]
    if args.limit:
        gs = gs[: args.limit]
    with ThreadPoolExecutor(args.workers) as ex:
        for gid, st in ex.map(lambda ig: render(ig[1], args.out, args.mux, 1000 + ig[0], args.base_only, args.proxy_dir, args.no_video, args.meta_only), enumerate(gs)):
            print(gid, st, flush=True)
            if "Connection reset" in st:
                sys.exit("connection reset; stopped")


if __name__ == "__main__":
    main()
