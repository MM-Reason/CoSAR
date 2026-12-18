"""Step 8: stratified test subset for the experiment tables (decided 2026-12-10).

The full test release (savr_test.jsonl) stays the published benchmark; the experiment tables use a subset of about
1,100 groups. Every family gets the same cap c (the largest c with sum_f min(n_f, c) <= target), so the overall score
is close to a mean over families and small families are kept whole. Inside a family the cap is split over strata
(participant x held-out class) in proportion to their sizes (largest remainder), then groups are drawn at random
inside each stratum. Whole groups are kept, with all members and all query times.

Writes release/savr_test_sub.jsonl (pool name "test_sub" for cosar.eval.savr --pool test_sub) and
release/stats_test_sub.md. Rerun after every step 7.

  python bench/step8_subset.py --dir bench/out/v3_full
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cap_for(sizes, target):
    c = 0
    while sum(min(n, c + 1) for n in sizes) <= target and c < max(sizes):
        c += 1
    return c


def allocate(strata, k):
    n = sum(len(v) for v in strata.values())
    quota = {s: k * len(v) / n for s, v in strata.items()}
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: (take[s] - quota[s], s))[:k - sum(take.values())]:
        take[s] += 1
    return take


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "bench/out/v3_full")
    ap.add_argument("--target", type=int, default=1100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rel = a.dir / "release"
    G = sorted((json.loads(l) for l in open(rel / "savr_test.jsonl") if l.strip()), key=lambda g: g["gid"])
    fams = defaultdict(list)
    for g in G:
        fams[g["family"]].append(g)
    c = cap_for([len(v) for v in fams.values()], a.target)
    rng = random.Random(a.seed)
    sub = []
    for f in sorted(fams):
        gs = fams[f]
        if len(gs) <= c:
            sub += gs
            continue
        strata = defaultdict(list)
        for g in gs:
            strata[(g["participant"], bool(g.get("class_heldout")))].append(g)
        for s, k in allocate(strata, c).items():
            sub += rng.sample(strata[s], k)
    sub.sort(key=lambda g: g["gid"])
    with open(rel / "savr_test_sub.jsonl", "w") as fo:
        for g in sub:
            fo.write(json.dumps(g) + "\n")

    def row(gs):
        ms = [m for g in gs for m in g["members"]]
        return len(gs), len(ms), sum(bool(g.get("class_heldout")) for g in gs), len({g["participant"] for g in gs})

    with open(rel / "stats_test_sub.md", "w") as fo:
        fo.write(f"# Test subset for the experiment tables (step 8)\n\nTarget {a.target} groups, cap {c} groups per family, "
                 f"seed {a.seed}; strata = participant x held-out class.\n\n")
        fo.write("| Family | Groups (full) | Groups (subset) | Members (subset) | Held-out class (full) | Held-out class (subset) "
                 "| Participants (subset) |\n|---|---|---|---|---|---|---|\n")
        sf = defaultdict(list)
        for g in sub:
            sf[g["family"]].append(g)
        for f in sorted(fams):
            n0, _, h0, _ = row(fams[f])
            n1, m1, h1, p1 = row(sf[f])
            fo.write(f"| {f} | {n0} | {n1} | {m1} | {h0} | {h1} | {p1} |\n")
        n0, m0, h0, p0 = row(G)
        n1, m1, h1, p1 = row(sub)
        fo.write(f"| All | {n0} | {n1} | {m1} | {h0} | {h1} | {p1} |\n\n")
        fo.write("| Participant | Groups (full) | Share (full) | Groups (subset) | Share (subset) |\n|---|---|---|---|---|\n")
        c0, c1 = Counter(g["participant"] for g in G), Counter(g["participant"] for g in sub)
        for p in sorted(c0):
            fo.write(f"| {p} | {c0[p]} | {c0[p] / n0:.3f} | {c1[p]} | {c1[p] / n1:.3f} |\n")
    print(f"test_sub: {n1} groups, {m1} members, cap {c} per family -> {rel / 'savr_test_sub.jsonl'}")


if __name__ == "__main__":
    main()
