"""Write the paper tables as CSV and as LaTeX tabular bodies (booktabs rows, 1 decimal, best per column in bold).

python -m cosar.analysis.tables --runs runs --out runs/analysis/tables [--tables main,abl_cigt,...] [--pool test]

main, ext_av, ext_gen and abl_cha are written in the paper layout (Zero-shot / best baseline / CoSAR; fixed delays collapsed);
<id>_all.csv keeps one row per manifest row."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .collect import BACKBONES, EXT_COLS, SPECS, TABLE_IDS, table_rows

LOWER_BETTER = {"PR", "nat_PR", "ms/step", "Memory", "RTF", "+Params"}
HIGHER_NOT_BOLD = {"+Params"}
AV_BASELINES = ("syncra", "acpo", "omnivinci")
TEX_SUB = [(r"\bL_prior\b", r"$\\mathcal{L}_{\\mathrm{prior}}$"), (r"\bpsi_m\b", r"$\\psi_m$"), (r"\bKhat\b", r"$\\hat{K}$"),
           (r"\b([LHMK]_?b?)=(\d)", r"$\1=\2$"), (r"\bomega=", r"$\\omega=$"), (r"\brho=", r"$\\rho=$"), (r"\blambda=", r"$\\lambda=$")]


def tex_label(s):
    s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    for pat, rep in TEX_SUB:
        s = re.sub(pat, rep, s)
    return s.replace("_", r"\_") if "$" not in s else s


def fmt(v, col):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if col in ("+Params",):
        return f"{v / 1e6:.1f}M" if v >= 1e5 else f"{v:g}"
    if col in ("RTF", "Memory", "Throughput", "ms/step"):
        return f"{v:.2f}" if col == "RTF" else f"{v:.1f}"
    return f"{v:.1f}"


def best_value(vals, col):
    ok = [(i, v) for i, v in enumerate(vals) if v is not None and not np.isnan(v)]
    if not ok or col in HIGHER_NOT_BOLD:
        return None
    return (min if col in LOWER_BETTER else max)(v for _, v in ok)


def latex_body(df, cols, label="row", group=None, group_labels=None, lead=None, bold=True):
    """booktabs rows. group: column whose value starts a block headed by an italic row; best per column is bold within a block.
    lead: columns printed before the metric columns (e.g. check marks)."""
    lead = lead or []
    ncol = (len(lead) or 1) + len(cols)
    lines = []
    blocks = [(None, df)] if group is None else list(df.groupby(group, sort=False))
    for bi, (g, sub) in enumerate(blocks):
        if bi:
            lines.append(r"\midrule")
        if g is not None and g != "":
            lines.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (ncol, tex_label((group_labels or {}).get(g, str(g)))))
        best = {c: best_value(list(sub[c]), c) if bold else None for c in cols}
        for i, (_, r) in enumerate(sub.reset_index(drop=True).iterrows()):
            cells = [("\\checkmark" if r[c] else "") for c in lead] if lead else [tex_label(str(r[label]))]
            for c in cols:
                s = fmt(r[c], c)
                cells.append(r"\textbf{%s}" % s if best[c] is not None and r[c] == best[c] else s)
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def paper_main(df, cols):
    out = []
    for bb, label in BACKBONES.items():
        sub = df[df.backbone == bb].set_index("method")

        def pick(m):
            return sub.loc[m] if m in sub.index else None

        rows = [("Zero-shot", pick("zeroshot")), ("Answer-only SFT", pick("answer_sft"))]
        av = [pick(m) for m in AV_BASELINES if pick(m) is not None]
        av = [r for r in av if not np.isnan(r["GAcc"])]
        rows.append(("Best AV training baseline", max(av, key=lambda r: r["GAcc"]) if av else None))
        st = [pick(m) for m in ("streamready", "videollm_online", "dispider") if pick(m) is not None]
        st = [r for r in st if not np.isnan(r["GAcc"])]
        rows += [("Best streaming baseline", max(st, key=lambda r: r["GAcc"]) if st else None), ("CoSAR", pick("cosar"))]
        for lbl, r in rows:
            rec = dict(backbone=bb, row=lbl)
            rec.update({c: (r[c] if r is not None else np.nan) for c in cols})
            out.append(rec)
    return pd.DataFrame(out)


def paper_ext(df, cols):
    out = []
    for bb in BACKBONES:
        sub = df[df.backbone == bb].set_index("method")
        base = sub.drop(index=[m for m in ("zeroshot", "cosar") if m in sub.index])
        for lbl, vals in (("Zero-shot", sub.loc["zeroshot", cols] if "zeroshot" in sub.index else None),
                          ("Best baseline", base[cols].max(skipna=True) if len(base) else None),
                          ("CoSAR", sub.loc["cosar", cols] if "cosar" in sub.index else None)):
            rec = dict(backbone=bb, row=lbl)
            rec.update({c: (vals[c] if vals is not None else np.nan) for c in cols})
            out.append(rec)
    return pd.DataFrame(out)


def paper_cha(df):
    by = df.set_index("name")
    fixed = df[df.name.str.startswith("fixed")]
    best = fixed.loc[fixed["TWAq"].idxmax()] if fixed["TWAq"].notna().any() else None
    order = [("Immediate", "immediate"), ("Fixed delay (best)", None), ("Confidence threshold", "conf"), ("Learned trigger", "trigger"),
             ("Hazard rule, type-agnostic", "hazard_agnostic"), ("Hazard rule, type-conditioned", "hazard_typed"),
             ("+ off-screen posterior", "hazard_typed_offscreen"), ("Distilled", "distilled"), ("Rule + distilled", "rule_distilled")]
    rows = []
    for lbl, n in order:
        r = best if n is None else (by.loc[n] if n in by.index else None)
        rows.append(dict(row=lbl, **{c: (r[c] if r is not None else np.nan) for c in ("PR", "TWAq", "AULC")}))
    return pd.DataFrame(rows)


def build(table_id, runs, pool, natural_pool, boot=0):
    """Returns (csv frame, raw frame, LaTeX body)."""
    raw = table_rows(table_id, pool, runs, natural_pool, boot)
    if table_id == "main":
        cols = [c for c, _, _ in SPECS["main"]]
        p = paper_main(raw, cols)
        return p, raw, latex_body(p, cols, group="backbone", group_labels=BACKBONES)
    if table_id in EXT_COLS:
        cols = EXT_COLS[table_id]
        p = paper_ext(raw, cols)
        return p, raw, latex_body(p, cols, group="backbone", group_labels=BACKBONES)
    if table_id == "abl_cha":
        p = paper_cha(raw)
        return p, raw, latex_body(p, ["PR", "TWAq", "AULC"])
    if table_id == "efficiency":
        cols = ["ms/step", "Memory", "Throughput", "RTF", "+Params"]
        p = raw.assign(row=raw["backbone"].map(BACKBONES).fillna("") + " " + raw["method"].map(dict(zeroshot="backbone", cosar="CoSAR")))
        return p, raw, latex_body(p, cols, bold=False)
    if table_id == "factorial":
        cols = [c for c, _, _ in SPECS["factorial"]]
        p = raw.sort_values(["cigt", "cpa", "cha"])
        return p, raw, latex_body(p, cols, lead=["cigt", "cpa", "cha"])
    if table_id == "transfer":
        cols = [c for c, _, _ in SPECS["transfer"]]
        return raw, raw, latex_body(raw, cols, group="group", group_labels=dict(domain="Source and scene", ngroups="Number of groups", size="Model size"))
    cols = [c for c, _, _ in SPECS[table_id]]
    return raw, raw, latex_body(raw, cols)


def write_tables(runs, out, tables=None, pool="test", natural_pool="natural", boot=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for t in tables or TABLE_IDS:
        csv, raw, tex = build(t, runs, pool, natural_pool, boot)
        csv.to_csv(out / f"{t}.csv", index=False)
        if csv is not raw:
            raw.to_csv(out / f"{t}_all.csv", index=False)
        (out / f"{t}.tex").write_text(tex)
        written.append(t)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/analysis/tables")
    ap.add_argument("--tables", default=None, help="comma-separated subset of " + ",".join(TABLE_IDS))
    ap.add_argument("--pool", default="test")
    ap.add_argument("--natural-pool", default="natural")
    ap.add_argument("--boot", type=int, default=0, help="bootstrap resamples for 95%% intervals in the _all.csv / raw columns")
    a = ap.parse_args(argv)
    done = write_tables(a.runs, a.out, a.tables.split(",") if a.tables else None, a.pool, a.natural_pool, a.boot)
    print("wrote", ", ".join(done), "to", a.out)


if __name__ == "__main__":
    main()
