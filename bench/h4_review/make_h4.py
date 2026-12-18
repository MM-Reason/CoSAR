"""H4 (insertion realism): 8 s clips, half with an inserted sound (one member of a rendered F1 group), half with a
real EPIC-Sounds event of the same class from a validation video; the event onset sits at 4 s +- 1 s in both.
Items are shuffled; the truth goes to bench/out/h4_key.json, outside the served folder."""
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from step2_render import FFMPEG, ff  # noqa: E402

N = 50
rng = np.random.default_rng(11)
(HERE / "clips").mkdir(exist_ok=True)
groups = {json.loads(l)["gid"]: json.loads(l) for l in open(ROOT / "bench/out/f1v1_groups_val.jsonl")}
done = sorted(p.parent.name for p in (ROOT / "bench/render").glob("*/meta.json"))[:N]
items = []
for gid in done:
    meta = json.load(open(ROOT / "bench/render" / gid / "meta.json"))
    m = meta["members"][int(rng.integers(len(meta["members"])))]
    g = groups[gid]
    L = g["clip"][1] - g["clip"][0]
    st = float(np.clip(m["t_insert_rel"] - 4 + rng.uniform(-1, 1), 0, max(0.0, L - 8)))
    items.append(dict(kind="inserted", sound_class=g["sound_class"], src=gid, k=m["k"], start=st))
cls = Counter(it["sound_class"] for it in items)
s = pd.read_csv(ROOT / "data/raw/epic_sounds/EPIC_Sounds_validation.csv")
tsec = lambda x: sum(float(p) * f for p, f in zip(x.split(":"), (3600, 60, 1)))
s["s"], s["e"] = s.start_timestamp.map(tsec), s.stop_timestamp.map(tsec)
s = s[(s.e - s.s >= 0.3) & (s.e - s.s <= 2.5) & (s.s > 6)]
for c, n in cls.items():
    pool = s[s["class"] == c]
    for _, r in pool.sample(min(n, len(pool)), random_state=int(rng.integers(1 << 30))).iterrows():
        items.append(dict(kind="real", sound_class=c, src=r.video_id, start=float(r.s - 4 + rng.uniform(-1, 1))))
order = rng.permutation(len(items))
items = [dict(items[i], idx=j + 1, clip=f"clips/{j + 1:03d}.mp4") for j, i in enumerate(order)]


def cut(it):
    out = HERE / it["clip"]
    if out.exists():
        return it["idx"], "skip"
    if it["kind"] == "inserted":
        d = ROOT / "bench/render" / it["src"]
        p = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{it['start']:.3f}", "-t", "8", "-i", str(d / "video.mp4"),
                            "-ss", f"{it['start']:.3f}", "-t", "8", "-i", str(d / f"m{it['k']}.wav"), "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "h264_videotoolbox", "-b:v", "900k", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out)],
                           capture_output=True, text=True)
        return it["idx"], "ok" if p.returncode == 0 else p.stderr[:120]
    ok, err = ff(lambda u: ["-ss", f"{it['start']:.3f}", "-t", "8", "-i", u, "-map", "0:v:0", "-map", "0:a:0",
                            "-vf", "scale=640:-2,fps=15", "-c:v", "h264_videotoolbox", "-b:v", "900k", "-ac", "1", "-ar", "16000",
                            "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out)], it["src"])
    return it["idx"], "ok" if ok else err


with ThreadPoolExecutor(3) as ex:
    for idx, st in ex.map(cut, items):
        print(idx, st, flush=True)
json.dump([dict(idx=it["idx"], clip=it["clip"], sound_class=it["sound_class"]) for it in items], open(HERE / "items.json", "w"), indent=1)
json.dump(items, open(ROOT / "bench/out/h4_key.json", "w"), indent=1)
print("items", len(items), Counter(it["kind"] for it in items))
