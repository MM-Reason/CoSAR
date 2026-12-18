"""Paired difference between two runs scored on the same pool (A - B), with a paired group bootstrap interval.

python -m cosar.eval.paired A.jsonl B.jsonl [--metrics Acc,GAcc,TWAq] [--where timing=forward] [--boot 1000]
python -m cosar.eval.paired A.jsonl B.jsonl --strata [--edges '[0, 0.4, 1.1, 2.3, 8]']

Prints CSV. Default: metric,diff,lo,hi. With --strata: stratum_kind,stratum,n,BAcc_A,BAcc_B,gain,lo,hi over the
n_amb, |lag| quartile and lag-sign strata of the binding rows (edges from A when not given)."""
import argparse
import json

import numpy as np

from ..utils.io import read_jsonl
from . import metrics as M
from .score import boot_fns


def strata_fns(rows_a, edges=None):
    edges = M.lag_quantile_edges(rows_a) if edges is None else np.asarray(edges)

    def sel(cond):
        return lambda rows: [x for x in M.binding_rows(rows) if cond(x)]

    def absq(i):
        return lambda x: int(np.searchsorted(edges[1:-1], abs(x["lag"]), side="right")) == i

    out = {}
    for b in M.NAMB4:
        out[("namb", b)] = sel(lambda x, b=b: M.namb_bin4(x.get("n_amb")) == b)
    for i in range(len(edges) - 1):
        out[("absq", f"q{i + 1}")] = sel(absq(i))
    out[("sign", "pos")] = sel(lambda x: x["lag"] >= 0)
    out[("sign", "neg")] = sel(lambda x: x["lag"] < 0)
    return out, edges


def fmt(v):
    return "NA" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metrics", default="Acc,GAcc,ARI,BAcc,BAcc_namb>=5,OffF1,PR,TWAq")
    ap.add_argument("--where", action="append", default=[], help="key=value filter applied to both runs")
    ap.add_argument("--strata", action="store_true")
    ap.add_argument("--edges", default=None)
    ap.add_argument("--T_c", type=float, default=3.0)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    ra, rb = read_jsonl(args.a), read_jsonl(args.b)
    for w in args.where:
        k, v = w.split("=", 1)
        ra = [r for r in ra if str(r.get(k)) == v]
        rb = [r for r in rb if str(r.get(k)) == v]
    if not args.strata:
        fns = {k: v for k, v in boot_fns(args.T_c).items() if k in args.metrics.split(",")}
        res = M.bootstrap_paired(ra, rb, fns, args.boot)
        print("metric,diff,lo,hi")
        for k in fns:
            print(",".join([k] + [fmt(x) for x in res[k]]))
        return
    sfns, edges = strata_fns(ra, json.loads(args.edges) if args.edges else None)
    fns = {f"{k}|{s}": (lambda rows, f=f: M.acc(f(rows))) for (k, s), f in sfns.items()}
    res = M.bootstrap_paired(ra, rb, fns, args.boot)
    print("stratum_kind,stratum,n,BAcc_A,BAcc_B,gain,lo,hi")
    for (k, s), f in sfns.items():
        d, lo, hi = res[f"{k}|{s}"]
        print(",".join([k, s, str(len(f(ra))), fmt(M.acc(f(ra))), fmt(M.acc(f(rb))), fmt(d), fmt(lo), fmt(hi)]))
    print("# absq edges: " + ", ".join(f"{e:.3f}" for e in edges))


if __name__ == "__main__":
    main()
