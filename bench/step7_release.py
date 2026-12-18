"""Step 7: apply the group filter, write the release files and the statistics (v3).

Release: out/<ver>/release/savr_{test,dev,train}.jsonl, all families in one file per pool, without groups that the
position probe solves (step 4) and without groups in which an action named in the question or options has a second
instance already under way at the clip start (about 1% of the groups). Statistics: out/<ver>/release/stats.md (tables) and out/<ver>/release/fig8/*.csv
(data for the statistics figure: groups per family, lags of on-screen insertions with the K density, n_amb and
evidence completeness at the real-time query).

  python bench/step7_release.py --dir bench/out/v3_local
"""
import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coupling_estimation"))
import coupling_lib as L  # noqa: E402

POOLS = ("test", "dev", "train")


def named_twice(g, byA):
    """An action named in the question or options also has an earlier instance still under way at the clip start, so
    the name does not pick out one action on screen (step 2 counts actions by onset only)."""
    c0, c1 = g["clip"]
    ga = byA[g["video_id"]]
    over, on = ga[(ga.e > c0) & (ga.s < c1)].narration.str.strip(), ga[(ga.s >= c0) & (ga.s <= c1)].narration.str.strip()
    names = [o.strip() for o in g["options"] if (on == o.strip()).any()]
    names += [g[k].strip() for k in ("action", "source_action") if isinstance(g.get(k), str)]
    return any((over == n).sum() > (on == n).sum() for n in names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "bench/out/v3_local")
    a = ap.parse_args()
    rel = a.dir / "release"
    (rel / "fig8").mkdir(parents=True, exist_ok=True)
    part = json.load(open(ROOT / "bench/out/partition.json"))
    fit = pickle.load(open(ROOT / part["fit"], "rb"))["train"]
    A, _, _, classes, _ = L.load(ROOT / "data/raw")
    byA = {v: x for v, x in A.groupby("video_id")}
    rows, ret, keep = [], [], {}
    for p in POOLS:
        keep[p] = []
        for f in sorted(a.dir.glob(f"f*_groups_{p}.jsonl")):
            fam = f.name[:2].upper()
            gs = [json.loads(l) for l in open(f)]
            st = json.load(open(a.dir / "step2" / f.with_suffix(".stats.json").name))
            kept = [g for g in gs if not (g.get("probe", {}).get("position_solved") or g.get("probe", {}).get("audio_solved"))]
            n_probe = len(kept)
            kept = [g for g in kept if not named_twice(g, byA)]
            keep[p] += kept
            ret.append(dict(pool=p, family=fam, anchors=st["anchors"], built=len(gs), after_probe=n_probe, after_names=len(kept),
                            with_paraphrase=sum(bool(g.get("paraphrases")) for g in kept),
                            with_forward=sum(g["query_times"]["forward"] is not None for g in kept)))
            ms = [m for g in kept for m in g["members"]]
            rows.append(dict(pool=p, family=fam, groups=len(kept), members=len(ms),
                             K=dict(sorted(Counter(len(g["members"]) for g in kept).items())),
                             videos=len({g["video_id"] for g in kept}), participants=len({g["participant"] for g in kept}),
                             heldout_class=sum(g.get("class_heldout", False) for g in kept),
                             onscreen=round(float(np.mean([bool(m.get("onscreen")) for m in ms])), 2) if ms else 0,
                             clip_min=round(float(np.median([g["clip"][1] - g["clip"][0] for g in kept])) / 60, 1) if kept else 0))
        with open(rel / f"savr_{p}.jsonl", "w") as fo:
            for g in keep[p]:
                fo.write(json.dumps(g) + "\n")
    with open(rel / "stats.md", "w") as fo:
        fo.write("# SAVR-Bench release statistics (local build)\n\n## Groups after the probe filter\n\n")
        fo.write("| Pool | Family | Groups | Members | K | Videos | Participants | Held-out class | On-screen share | Median clip (min) |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            fo.write(f"| {r['pool']} | {r['family']} | {r['groups']} | {r['members']} | {r['K']} | {r['videos']} | {r['participants']} | "
                     f"{r['heldout_class']} | {r['onscreen']} | {r['clip_min']} |\n")
        for p in POOLS:
            fo.write(f"\n{p} total: {sum(r['groups'] for r in rows if r['pool'] == p)} groups, "
                     f"{sum(r['members'] for r in rows if r['pool'] == p)} members\n")
        fo.write("\n## Retention per step\n\nAnchors tried (step 2) → groups built (steps 1–2) → kept by the position-probe and audio-only-probe filters (step 4) "
                 "→ kept after removing groups in which a named action has a second instance under way at the clip start; "
                 "groups with at least one accepted paraphrase (step 3) and with a forward query time (step 5) are counts within the kept groups.\n\n")
        fo.write("| Pool | Family | Anchors tried | Built | After probe | Unambiguous names | With paraphrase | With forward query |\n|---|---|---|---|---|---|---|---|\n")
        for r in ret:
            fo.write(f"| {r['pool']} | {r['family']} | {r['anchors']} | {r['built']} | {r['after_probe']} | {r['after_names']} | {r['with_paraphrase']} | {r['with_forward']} |\n")
    test = keep["test"]
    with open(rel / "fig8/groups_per_family.csv", "w") as fo:
        w = csv.writer(fo)
        w.writerow(["family", "groups", "members", "heldout_class"])
        for fam in sorted({g["family"] for g in test}):
            gs = [g for g in test if g["family"] == fam]
            w.writerow([fam, len(gs), sum(len(g["members"]) for g in gs), sum(g.get("class_heldout", False) for g in gs)])
    grid = np.linspace(-8, 8, 321)
    lag_rows, dens_rows = [], []
    for g in test:
        for m in g["members"]:
            if m.get("lag") is not None and m.get("onscreen") and m["inserts"]:
                lag_rows.append([g["family"], g["assets"][m["inserts"][0]["a"]]["cls"], m["lag"]])
    for name in sorted({r[1] for r in lag_rows}):
        c = classes.index(name)
        d = L.kern(grid, fit["mu"], fit["bm"], fit["bp"]) @ fit["alpha"][c]
        dens_rows += [[name, round(float(x), 2), float(y)] for x, y in zip(grid, d)]
    with open(rel / "fig8/onscreen_lags.csv", "w") as fo:
        csv.writer(fo).writerows([["family", "class", "lag"]] + lag_rows)
    with open(rel / "fig8/khat_density.csv", "w") as fo:
        csv.writer(fo).writerows([["class", "lag", "density"]] + dens_rows)
    with open(rel / "fig8/namb_timing.csv", "w") as fo:
        w = csv.writer(fo)
        w.writerow(["family", "n_amb", "complete_forward", "complete_realtime", "complete_retrospective"])
        for g in test:
            for m in g["members"]:
                c = m["complete_at_query"]
                w.writerow([g["family"], m.get("n_amb"), c["forward"], c["realtime"], c["retrospective"]])
    print(open(rel / "stats.md").read())


if __name__ == "__main__":
    main()
