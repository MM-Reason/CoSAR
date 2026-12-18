"""Cut one short clip per H3 row from the public EPIC-KITCHENS-100 videos (range reads, no full download) and write
items.json with the clip offset, the matched action, and the other annotated actions inside the +-8 s matching window."""
import csv
import json
import subprocess
import sys
import time
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FFMPEG = os.environ.get("COSAR_FFMPEG", "ffmpeg")
BASE = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"
BASE55 = "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d"
WIN = 8.0


def tsec(x):
    h, m, s = x.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


rows = list(csv.DictReader(open(ROOT / "coupling_estimation/H3_samples.csv")))
ann = {}
for split in ("train", "validation"):
    for r in csv.DictReader(open(ROOT / f"data/raw/epic100/EPIC_100_{split}.csv")):
        ann.setdefault(r["video_id"], []).append((tsec(r["start_timestamp"]), tsec(r["stop_timestamp"]), r["narration"]))

items = []
for k, r in enumerate(rows):
    vid, ts, ta = r["video_id"], tsec(r["sound_onset_hms"]), tsec(r["action_start_hms"])
    lo, hi = min(ts, ta) - 2.5, max(ts, ta) + 2.5
    if hi - lo < 8:
        mid = (lo + hi) / 2
        lo, hi = mid - 4, mid + 4
    hi = min(hi, lo + 16)
    lo = max(lo, 0.0)
    cands = sorted((a, b, n) for a, b, n in ann.get(vid, []) if ts - WIN <= a <= ts + WIN)
    items.append(dict(idx=k + 1, video_id=vid, clip=f"clips/{k + 1:02d}_{vid}.mp4", clip_start=round(lo, 3),
                      clip_len=round(hi - lo, 3), sound_t=round(ts - lo, 3), action_t=round(ta - lo, 3),
                      sound_onset_hms=r["sound_onset_hms"], action_start_hms=r["action_start_hms"],
                      sound_class=r["sound_class"], sound_description=r["sound_description"],
                      matched_action=r["matched_action_narration"], posterior=float(r["posterior"]),
                      null_posterior=float(r["null_posterior"]),
                      candidates=[dict(t=round(a - lo, 2), lag=round(ts - a, 2), narration=n,
                                       matched=(n == r["matched_action_narration"] and abs(a - ta) < 0.05))
                                  for a, b, n in cands]))
json.dump(items, open(HERE / "items.json", "w"), indent=1)

for it in items:
    out = HERE / it["clip"]
    if out.exists() and out.stat().st_size > 100_000:
        continue
    pid, vid = it["video_id"][:3], it["video_id"]
    t0 = time.time()
    for url in (f"{BASE}/{pid}/videos/{vid}.MP4", f"{BASE55}/videos/train/{pid}/{vid}.MP4",
                f"{BASE55}/videos/test/{pid}/{vid}.MP4"):
        cmd = [str(FFMPEG), "-nostdin", "-loglevel", "error", "-y", "-ss", f"{it['clip_start']:.3f}", "-i", url,
               "-t", f"{it['clip_len']:.3f}", "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale=640:-2,fps=15",
               "-c:v", "h264_videotoolbox", "-b:v", "900k", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
               str(out)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        ok = p.returncode == 0 and out.exists()
        if ok or "404" not in p.stderr:
            break
    print(f"{it['idx']:02d} {it['video_id']} {'ok' if ok else 'FAIL'} {time.time() - t0:.0f}s "
          f"{out.stat().st_size // 1024 if ok else 0} KB {p.stderr.strip()[:120]}", flush=True)
    if not ok and "Connection reset" in p.stderr:
        sys.exit("connection reset; stopped")
print("done", sum((HERE / it["clip"]).exists() for it in items), "of", len(items))
