"""RQ1: do existing models reflect the coupling distribution? Audio necessity (MuteGap per family from the __mute files),
binding accuracy against n_amb and the distribution of tau - tau_ev per controller, on the zero-shot backbones.

python -m cosar.analysis.rq1 --runs runs --out runs/analysis/rq1 [--pool test]
Writes rq1_mutegap.csv, rq1_bacc_namb.csv, rq1_gap.csv, fig_diag_audio.pdf, fig_diag_bind.pdf."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..eval import metrics as M
from .collect import BACKBONES, load_manifest, load_rows, primary_tag
from .figures import ACCENT, GREYS, LAG_RANGE, load_attn, save, style, sub_caption

NAMB = M.NAMB4


def runs_of(runs, pool, methods=("zeroshot",)):
    """[(config name, backbone, controller tag, rows)] for configs of the given methods with predictions."""
    out = []
    for _, e in load_manifest().iterrows():
        bb, _, meth = e["name"].partition("_")
        if bb in BACKBONES and meth in methods:
            for tag in e["controllers"]:
                rows = load_rows(runs, e["name"], pool, tag)
                if rows:
                    out.append((e["name"], bb, tag, rows))
    return out


def pairs(rows, mute):
    idx = {(r["gid"], r["k"], r["timing"]): r for r in mute}
    return [(r, idx[key]) for r in rows if (key := (r["gid"], r["k"], r["timing"])) in idx]


def mutegap_table(runs, pool="test", methods=("zeroshot", "cosar")):
    """MuteGap = Acc - Acc_mute and the share of answers that change when the audio is muted, per family."""
    recs = []
    for _, e in load_manifest().iterrows():
        bb, _, meth = e["name"].partition("_")
        if bb not in BACKBONES or meth not in methods:
            continue
        tag = primary_tag(e["controllers"])
        rows, mute = load_rows(runs, e["name"], pool, tag), load_rows(runs, e["name"], pool, tag, "__mute")
        if not rows or not mute:
            continue
        for fam, rs in [("all", rows)] + sorted(M.by(rows, "family").items()):
            rm = mute if fam == "all" else [r for r in mute if r["family"] == fam]
            pr = pairs(rs, rm)
            recs.append(dict(method=e["name"], family=fam, n=len(rs), Acc=100 * M.acc(rs), Acc_mute=100 * M.acc(rm) if rm else np.nan,
                             MuteGap=100 * M.mute_gap(rs, rm) if rm else np.nan,
                             audio_necessity=100 * float(np.mean([a["answer_pred"] != b["answer_pred"] for a, b in pr])) if pr else np.nan))
    return pd.DataFrame(recs, columns=["method", "family", "n", "Acc", "Acc_mute", "MuteGap", "audio_necessity"])


def bacc_by_namb(runs, pool="test", methods=("zeroshot",)):
    recs = []
    for name, _, tag, rows in runs_of(runs, pool, methods):
        b = M.bacc(rows)
        for k in NAMB:
            br = [r for r in M.binding_rows(rows) if M.namb_bin4(r.get("n_amb")) == k]
            # Cor. 1.2 without a temporal prior: uniform over the content-compatible candidates among the non-null options
            ref = 100 * np.mean([1 / min(max(r["n_amb"], 1), len(r["probs"]) - 1) for r in br]) if br else np.nan
            recs.append(dict(method=name, controller=tag, n_amb=k, BAcc=100 * b.get(f"BAcc_namb{k}", np.nan), n=len(br), reference=ref))
    return pd.DataFrame(recs, columns=["method", "controller", "n_amb", "BAcc", "n", "reference"])


def gap_samples(runs, pool="test", methods=("zeroshot",)):
    return {f"{n}/{t}": np.array([r["tau"] - r["tau_ev"] for r in rows]) for n, _, t, rows in runs_of(runs, pool, methods)}


def gap_table(samples):
    recs = [dict(method=k, n=len(v), mean=v.mean(), median=np.median(v), p10=np.percentile(v, 10), p90=np.percentile(v, 90),
                 premature=100 * float((v < -1e-6).mean())) for k, v in samples.items() if len(v)]
    return pd.DataFrame(recs, columns=["method", "n", "mean", "median", "p10", "p90", "premature"])


def fig_diag_audio(runs, out, mg, pool="test", backbone="minicpmo45"):
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2))
    z = mg[(mg.method == f"{backbone}_zeroshot") & (mg.family != "all")]
    if len(z):
        a.bar(range(len(z)), z["audio_necessity"], color=ACCENT, width=0.6)
        a.set_xticks(range(len(z)), z["family"])
    a.set_ylabel("Answers changed by muting (%)")
    a.set_xlabel("Family")
    att = load_attn(runs, f"{backbone}_zeroshot", pool)
    if att and "lag_profile_bins" in att and "lag_profile_mass" in att:
        x = np.asarray(att["lag_profile_bins"], float)
        m = np.atleast_2d(np.asarray(att["lag_profile_mass"], float))
        for i, row in enumerate(m):
            xs = x[: len(row)] if x.ndim == 1 and len(x) >= len(row) else np.linspace(*LAG_RANGE, len(row))
            b.plot(xs, row, color=[GREYS[3], GREYS[2], GREYS[0]][min(i, 2)], lw=0.9)
    b.set_xlabel(r"Lag $\Delta$ (s)")
    b.set_ylabel("Attention mass")
    sub_caption(a, "(a)")
    sub_caption(b, "(b)")
    return save(fig, out, "fig_diag_audio")


def fig_diag_bind(out, bn, samples):
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for i, (m, g) in enumerate(bn.groupby("method")):
        a.plot(range(len(g)), g["BAcc"], "-o", color=ACCENT if i == 0 else GREYS[min(i, 3)], label=m)
        a.set_xticks(range(len(g)), g["n_amb"])
    if len(bn):
        ref = bn.groupby("n_amb", sort=False)["reference"].first()
        a.plot(range(len(ref)), ref.values, "--", color=GREYS[2], lw=0.8, label=r"$1/\min(n_{\mathrm{amb}},\,\#\mathrm{options}-1)$")
        a.legend()
    a.set_xlabel(r"Compatible candidates $n_{\mathrm{amb}}$")
    a.set_ylabel("BAcc (%)")
    for i, (k, v) in enumerate(samples.items()):
        if len(v):
            xs = np.sort(v)
            b.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=ACCENT if i == 0 else GREYS[min(i, 3)], label=k)
    if samples:
        b.legend()
    b.axvline(0, color=GREYS[1], lw=0.5)
    b.set_xlabel(r"$\tau-\tau_{\mathrm{ev}}$ (s)")
    b.set_ylabel("Cumulative share")
    sub_caption(a, "(a)")
    sub_caption(b, "(b)")
    return save(fig, out, "fig_diag_bind")


def run(runs, out, pool="test", backbone="minicpmo45"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mg = mutegap_table(runs, pool)
    bn = bacc_by_namb(runs, pool)
    samples = gap_samples(runs, pool, ("zeroshot", "cosar"))
    mg.to_csv(out / "rq1_mutegap.csv", index=False)
    bn.to_csv(out / "rq1_bacc_namb.csv", index=False)
    gap_table(samples).to_csv(out / "rq1_gap.csv", index=False)
    fig_diag_audio(runs, out, mg, pool, backbone)
    fig_diag_bind(out, bn, samples)
    return mg, bn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/analysis/rq1")
    ap.add_argument("--pool", default="test")
    ap.add_argument("--backbone", default="minicpmo45")
    a = ap.parse_args(argv)
    run(a.runs, a.out, a.pool, a.backbone)
    print("wrote RQ1 tables and figures to", a.out)


if __name__ == "__main__":
    main()
