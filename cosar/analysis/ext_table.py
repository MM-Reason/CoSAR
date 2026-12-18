"""Return table of the external benchmarks (Tables ext_av and ext_gen): one CSV row per (run, benchmark, metric) with
an item-bootstrap 95% interval for the headline metrics, and paired differences between two runs on the items both
answered (same resamples for both runs).

python -m cosar.analysis.ext_table --runs minicpmo45_zeroshot minicpmo45_acpo minicpmo45_cosar \\
    --pairs minicpmo45_cosar:minicpmo45_acpo minicpmo45_cosar:minicpmo45_zeroshot --boot 1000 > ext_return.csv"""
import argparse
import random
import sys
from pathlib import Path

from ..eval.external import get_adapter
from ..paths import RUNS as COSAR_RUNS
from ..utils.io import read_jsonl

HEADLINE = {
    "dave": ["DAVE_Sync_clean", "DAVE_clean", "DAVE_Sync", "DAVE"],
    "mmabench": ["MMA", "acc/visual/aligned", "acc/visual/misaligned", "acc/audio/aligned", "acc/audio/misaligned"],
    "avhbench": ["AVH"],
    "phostream": ["PhoStream", "score/instant", "score/backward", "score/forward", "early/forward"],
    "streamingbench_omni": ["overall"],
    "dailyomni": ["overall"],
    "worldsense": ["overall"],
    "videomme": ["overall"],
}
BENCHES = list(HEADLINE)


def rows_of(run, bench):
    d = Path(COSAR_RUNS) / run / "ext"
    f = d / f"{bench}.judged.jsonl" if bench == "phostream" else d / f"{bench}.jsonl"
    return read_jsonl(f) if f.exists() else None


def boot(adapter, rows, keys, n, seed=0):
    rng = random.Random(seed)
    vals = {k: [] for k in keys}
    for _ in range(n):
        s = adapter.aggregate([rows[rng.randrange(len(rows))] for _ in rows])
        for k in keys:
            if k in s:
                vals[k].append(s[k])
    out = {}
    for k, v in vals.items():
        if v:
            v.sort()
            out[k] = (v[int(0.025 * len(v))], v[min(int(0.975 * len(v)), len(v) - 1)])
    return out


def paired(adapter, ra, rb, keys, n, seed=0):
    a = {r["item_id"]: r for r in ra}
    b = {r["item_id"]: r for r in rb}
    ids = sorted(set(a) & set(b))
    rng = random.Random(seed)
    sa, sb = adapter.aggregate([a[i] for i in ids]), adapter.aggregate([b[i] for i in ids])
    diffs = {k: [] for k in keys}
    for _ in range(n):
        smp = [ids[rng.randrange(len(ids))] for _ in ids]
        x, y = adapter.aggregate([a[i] for i in smp]), adapter.aggregate([b[i] for i in smp])
        for k in keys:
            if k in x and k in y:
                diffs[k].append(x[k] - y[k])
    out = {}
    for k, v in diffs.items():
        if v and k in sa and k in sb:
            v.sort()
            out[k] = (sa[k] - sb[k], v[int(0.025 * len(v))], v[min(int(0.975 * len(v)), len(v) - 1)], len(ids))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--benchmarks", nargs="*", default=BENCHES)
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B, difference A - B on shared items")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    w = sys.stdout
    w.write("kind,run,benchmark,metric,value,lo,hi,n\n")
    for run in args.runs:
        for b in args.benchmarks:
            rows = rows_of(run, b)
            if not rows:
                continue
            ad = get_adapter(b)
            s = ad.aggregate(rows)
            ci = boot(ad, rows, HEADLINE[b], args.boot) if args.boot else {}
            for k, v in s.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    lo, hi = ci.get(k, ("", ""))
                    w.write(f"value,{run},{b},{k},{v:.4f},{lo if lo == '' else f'{lo:.4f}'},"
                            f"{hi if hi == '' else f'{hi:.4f}'},{len(rows)}\n")
    for p in args.pairs:
        ra_name, rb_name = p.split(":")
        for b in args.benchmarks:
            ra, rb = rows_of(ra_name, b), rows_of(rb_name, b)
            if not ra or not rb:
                continue
            for k, (d, lo, hi, n) in paired(get_adapter(b), ra, rb, HEADLINE[b], args.boot or 1000).items():
                w.write(f"diff,{ra_name}-{rb_name},{b},{k},{d:.4f},{lo:.4f},{hi:.4f},{n}\n")


if __name__ == "__main__":
    main()
