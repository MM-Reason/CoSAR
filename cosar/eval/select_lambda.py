"""Selects the CHA cost lambda on the dev pool: the value with the highest TWAq (ties: lower PR) among the dev
predictions of the lambda sweep, and writes a copy of the Stage 3 calibration with that lambda.

python -m cosar.eval.select_lambda --preds runs/lam*/eval/dev/cha.jsonl --calib runs/minicpmo45_cosar/stage3/calib.json \
    --out runs/minicpmo45_cosar/stage3/calib_selected.json"""
import argparse
import json

from ..utils.io import read_jsonl
from . import metrics as M


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--T_c", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = []
    for p in args.preds:
        rows = read_jsonl(p)
        if not rows:
            continue
        lam = rows[0].get("controller_spec", {}).get("lam")
        res.append(dict(path=p, lam=lam, TWAq=M.twa_q(rows, args.T_c), TWA=M.twa(rows, args.T_c), PR=M.premature_rate(rows), Acc=M.acc(rows),
                        latency=M.mean_latency(rows)))
    best = max(res, key=lambda r: (r["TWAq"], -r["PR"]))
    calib = json.load(open(args.calib))
    calib.update(lam=best["lam"], lam_selection=res)
    json.dump(calib, open(args.out, "w"))
    print(json.dumps(dict(selected=best, n=len(res))))


if __name__ == "__main__":
    main()
