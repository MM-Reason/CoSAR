"""Score H4: detection accuracy (inserted vs real) with a Wilson interval, mean naturalness per kind, per-class breakdown."""
import csv
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
key = {it["idx"]: it for it in json.load(open(HERE.parents[1] / "bench/out/h4_key.json"))}
rows = [r for r in csv.DictReader(open(HERE / "H4_judgements.csv")) if r["label"]]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


hit = [key[int(r["idx"])]["kind"] == r["label"] for r in rows]
lo, hi = wilson(sum(hit), len(hit))
print(f"judged {len(rows)} / {len(key)}; detection accuracy {sum(hit)}/{len(hit)} = {sum(hit) / max(1, len(hit)):.3f} "
      f"(95% Wilson {lo:.2f} to {hi:.2f}); pass if below 0.65")
nat = defaultdict(list)
for r in rows:
    if r["natural"]:
        nat[key[int(r["idx"])]["kind"]].append(int(r["natural"]))
for k, v in nat.items():
    print(f"naturalness {k}: mean {sum(v) / len(v):.2f} (n={len(v)})")
by = defaultdict(lambda: [0, 0])
for r, h in zip(rows, hit):
    c = key[int(r["idx"])]["sound_class"]
    by[c][0] += h
    by[c][1] += 1
for c, (k, n) in sorted(by.items(), key=lambda x: -x[1][1]):
    print(f"  {c:32s} {k}/{n}")
sub = defaultdict(lambda: [0, 0])
for r, h in zip(rows, hit):
    it = key[int(r["idx"])]
    if it["kind"] == "inserted":
        m = json.load(open(HERE.parents[1] / "bench/render" / it["src"] / "meta.json"))["members"][it["k"]]
        s = "inserted, no visible source" if m["label"].startswith("none of") else "inserted, after a visible action"
        sub[s][0] += h
        sub[s][1] += 1
for s, (k, n) in sub.items():
    print(f"{s}: detected {k}/{n}")
