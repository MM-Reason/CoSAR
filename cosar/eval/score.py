"""Score prediction files: overall, per query timing, per family, inserted vs held-out classes, with bootstrap
intervals over groups. A matching muted run (same method, --mute) gives MuteGap.

python -m cosar.eval.score runs/x/pred_test.jsonl [--mute runs/x/pred_test_mute.jsonl] --out runs/x/score_test.json"""
import argparse
import json
from pathlib import Path

from ..data.groups import load_groups
from ..utils.io import read_jsonl
from . import metrics as M


def score(rows, rows_mute=None, T_c=3.0, edges=None, group_sizes=None, boot=0):
    out = {"all": M.summarize(rows, rows_mute, T_c, edges, group_sizes)}
    for key in ("timing", "family", "class_heldout"):
        for v, rs in sorted(M.by(rows, key).items(), key=lambda x: str(x[0])):
            rm = [r for r in rows_mute if r.get(key) == v] if rows_mute else None
            out[f"{key}={v}"] = M.summarize(rs, rm, T_c, edges, group_sizes)
    if boot:
        out["ci95"] = M.bootstrap_many(rows, boot_fns(T_c), boot)
    if any("n_reason_tokens" in r for r in rows):
        out["reasoning"] = reasoning_stats(rows)
    return out


def reasoning_stats(rows):
    """Explicit-reasoning rows (cosar.eval.savr --reason): reasoning length, truncation rate, and how often the answer
    after reasoning differs from the direct answer read at the same step (and in which direction)."""
    rs = [r for r in rows if "n_reason_tokens" in r]
    n = max(len(rs), 1)
    changed = [r for r in rs if r["answer_pred"] != r["answer_direct"]]
    return dict(n=len(rs), tokens_mean=sum(r["n_reason_tokens"] for r in rs) / n,
                truncated=sum(bool(r["reason_truncated"]) for r in rs) / n, changed=len(changed) / n,
                wrong_to_right=sum(r["answer_pred"] == r["answer_true"] for r in changed) / n,
                right_to_wrong=sum(r["answer_direct"] == r["answer_true"] for r in changed) / n,
                Acc_direct=sum(r["answer_direct"] == r["answer_true"] for r in rs) / n)


def boot_fns(T_c=3.0):
    """Metrics that get bootstrap intervals (shared with cosar.eval.paired)."""
    return {"Acc": M.acc, "GAcc": M.gacc, "ARI": M.ari,
            "BAcc": lambda r: M.acc(M.binding_rows(r)),
            "BAcc_namb>=5": lambda r: M.acc([x for x in M.binding_rows(r) if (x.get("n_amb") or 0) >= 5]),
            "OffF1": M.off_f1, "PR": M.premature_rate, "TWA": lambda r: M.twa(r, T_c), "TWAq": lambda r: M.twa_q(r, T_c)}


def group_sizes_from_bench(root, pool):
    return {g.gid: g.K for g in load_groups(root, pools=[pool])} if root else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--mute", default=None)
    ap.add_argument("--T_c", type=float, default=3.0)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--edges", default=None, help="JSON list of |lag| quantile edges shared across methods")
    ap.add_argument("--restrict", default=None, help="keep only groups (gid) present in this prediction file")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = read_jsonl(args.pred)
    rm = read_jsonl(args.mute) if args.mute else None
    if args.restrict:
        keep = {r["gid"] for r in read_jsonl(args.restrict)}
        rows = [r for r in rows if r["gid"] in keep]
        rm = [r for r in rm if r["gid"] in keep] if rm else rm
    res = score(rows, rm, args.T_c, json.loads(args.edges) if args.edges else None, boot=args.boot)
    out = Path(args.out or Path(args.pred).with_name(Path(args.pred).stem + "_score.json"))
    json.dump(res, open(out, "w"), indent=1)
    a = res["all"]
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}))


if __name__ == "__main__":
    main()
