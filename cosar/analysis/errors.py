"""RQ7: categorise wrong answers.

Categories, first match wins: anchor (CHA anchor missing or its onset > 1 s from tau_arr), offscreen (none option predicted for an
on-screen member or the reverse), dense (n_amb >= 3), lag_window (|lag| > 8 s or tau_arr - tau_q > 8 s), other.
The anchor test applies only to runs of the CHA family (controller name starting with cha, or any recorded anchor).

python -m cosar.analysis.errors --runs runs --out runs/analysis/tables [--pool test]"""
import argparse
from pathlib import Path

import pandas as pd

from .collect import load_manifest, load_rows, primary_tag

CATEGORIES = ("anchor", "offscreen", "dense", "lag_window", "other")
ANCHOR_TOL, WINDOW = 1.0, 8.0


def has_anchor_head(rows):
    return any(r.get("anchor") for r in rows) or any(str(r.get("controller", "")).startswith("cha") for r in rows)


def categorize(r, anchor_head=True):
    """Category of a wrong row, or None if the answer is correct."""
    if r["answer_pred"] == r["answer_true"]:
        return None
    a = r.get("anchor")
    if anchor_head and r.get("tau_arr") is not None and (not a or abs(a["onset"] - r["tau_arr"]) > ANCHOR_TOL):
        return "anchor"
    nl = r.get("none_letter")
    if nl and ((r["answer_pred"] == nl and r.get("onscreen") is not False) or (r["answer_pred"] != nl and r.get("onscreen") is False)):
        return "offscreen"
    if (r.get("n_amb") or 0) >= 3:
        return "dense"
    lag, tq, ta = r.get("lag"), r.get("tau_q"), r.get("tau_arr")
    if (lag is not None and abs(lag) > WINDOW) or (ta is not None and tq is not None and ta - tq > WINDOW):
        return "lag_window"
    return "other"


def count_errors(rows):
    ah = has_anchor_head(rows)
    recs = []
    for r in rows:
        c = categorize(r, ah)
        recs.append(dict(family=r.get("family"), category=c, wrong=c is not None))
    return pd.DataFrame(recs)


def error_tables(runs, pool="test", manifest=None):
    """(per family and method, per method) long-format count frames over every manifest run with predictions."""
    man = load_manifest() if manifest is None else manifest
    fam, meth = [], []
    for _, e in man.iterrows():
        tag = primary_tag(e["controllers"])
        rows = load_rows(runs, e["name"], pool, tag)
        if not rows:
            continue
        d = count_errors(rows)
        label = f"{e['name']}/{tag}"
        for f, g in d.groupby("family"):
            c = g[g.wrong].category.value_counts()
            fam.append(dict(method=label, family=f, n=len(g), n_wrong=int(g.wrong.sum()), **{k: int(c.get(k, 0)) for k in CATEGORIES}))
        c = d[d.wrong].category.value_counts()
        meth.append(dict(method=label, n=len(d), n_wrong=int(d.wrong.sum()), **{k: int(c.get(k, 0)) for k in CATEGORIES}))
    cols_f = ["method", "family", "n", "n_wrong", *CATEGORIES]
    cols_m = ["method", "n", "n_wrong", *CATEGORIES]
    return pd.DataFrame(fam, columns=cols_f), pd.DataFrame(meth, columns=cols_m)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/analysis/tables")
    ap.add_argument("--pool", default="test")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f, m = error_tables(a.runs, a.pool)
    f.to_csv(out / "errors_by_family.csv", index=False)
    m.to_csv(out / "errors_by_method.csv", index=False)
    print(f"{len(m)} runs categorised")


if __name__ == "__main__":
    main()
