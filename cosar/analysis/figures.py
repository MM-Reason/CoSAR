"""Vector PDFs of the experiment figures: frontier, sensitivity, rq_audio, rq_binding, timing.

python -m cosar.analysis.figures --runs runs --out runs/analysis/figures [--figures frontier,timing] [--backbone minicpmo45]
       [--thresholds runs/analysis/thresholds.json]   # {"kappa": float, "gamma": float} for the shaded interval [kappa, kappa/gamma]

A panel without data is drawn empty; nothing raises on missing runs."""
import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..eval import metrics as M
from .collect import FIXED_TAGS, entries, lambda_names, load_manifest, load_rows, load_json, table_rows

ACCENT = "#B5342B"
GREYS = ["#222222", "#555555", "#808080", "#A8A8A8"]
TIMINGS = ("retrospective", "realtime", "forward")
LAG_RANGE = (-8.0, 8.0)


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "legend.frameon": False,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    })


def sub_caption(ax, text, dy=-0.30):
    ax.text(0.5, dy, text, transform=ax.transAxes, ha="center", va="top", fontsize=8)


def save(fig, out, name):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.pdf"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def pooled(runs, name, pool, tag, clock="paused"):
    """Rows of one run; with clock='real' the __real file is preferred and the paused file is the fallback."""
    if clock == "real":
        r = load_rows(runs, name, pool, tag, "__real")
        if r:
            return r
    return load_rows(runs, name, pool, tag)


def first_rows(runs, pool, tag, main, clock="real", names=()):
    for n in (main, *names, tag):
        r = pooled(runs, n, pool, tag, clock)
        if r:
            return r
    return None


def pt(rows):
    return (M.mean_latency(rows), M.acc(rows)) if rows else None


def frontier_data(runs, backbone="minicpmo45", pool="test", clock="real", manifest=None):
    """{family: [(latency, acc, label), ...]} per timing: {timing: {family: points}}."""
    man = load_manifest() if manifest is None else manifest
    main = f"{backbone}_cosar"
    fams = {"CHA (rule)": [(main, "cha")] + [(n, "cha") for n in lambda_names(man)],
            "Fixed delay": [(main, t) for t in FIXED_TAGS], "Confidence": [(main, "conf")], "Learned trigger": [(main, "trigger")],
            "CHA (distilled)": [(main, "distilled")], "Immediate": [(main, "immediate")], "Oracle": [(main, "oracle")]}
    out = {t: {} for t in TIMINGS}
    for fam, srcs in fams.items():
        for name, tag in srcs:
            rows = first_rows(runs, pool, tag, name, clock) if name == main else pooled(runs, name, pool, tag, clock)
            if not rows:
                continue
            for t in TIMINGS:
                p = pt([r for r in rows if r["timing"] == t])
                if p:
                    out[t].setdefault(fam, []).append((*p, tag if name == main else name))
    return out


def fig_frontier(runs, out, backbone="minicpmo45", **kw):
    style()
    data = frontier_data(runs, backbone, kw.get("pool", "test"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    marks = {"Fixed delay": ("s", GREYS[1]), "Confidence": ("^", GREYS[2]), "Learned trigger": ("v", GREYS[0]),
             "Immediate": ("D", GREYS[3]), "Oracle": ("*", GREYS[3])}
    for ax, t, cap in zip(axes, TIMINGS, "abc"):
        for fam, pts in data[t].items():
            xs, ys = zip(*sorted((p[0], p[1]) for p in pts))
            xs, ys = np.array(xs), 100 * np.array(ys)
            curve = len(pts) >= 2
            lab = f"{fam} ({100 * M.aulc([(x, y / 100) for x, y in zip(xs, ys)]):.1f})" if curve else fam
            if fam == "CHA (rule)":
                ax.plot(xs, ys, "-o", color=ACCENT, label=lab, zorder=3)
            elif fam == "CHA (distilled)":
                ax.plot(xs, ys, "--o", color=ACCENT, mfc="white", label=lab, zorder=3)
            else:
                m, c = marks[fam]
                ax.plot(xs, ys, "-" if curve else "none", marker=m, color=c, lw=0.8, label=lab)
        ax.set_xlabel("Mean latency (s)")
        sub_caption(ax, f"({cap})")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", handlelength=1.6)
    axes[0].set_ylabel("Accuracy (%)")
    return save(fig, out, "fig_frontier")


def _series(df, pattern, cast=float):
    pts = []
    for _, r in df.iterrows():
        m = re.fullmatch(pattern, r["name"])
        if m:
            pts.append((cast(m.group(1)), r))
    return sorted(pts, key=lambda x: x[0])


def fig_sensitivity(runs, out, pool="test", **kw):
    style()
    cig = table_rows("abl_cigt", pool, runs)
    cpa = table_rows("abl_cpa", pool, runs)
    panels = [(cig, r"K(\d+)", "GAcc", "Group size $K$", int), (cig, r"omega([\d.]+)", "GAcc", r"Mixing ratio $\omega$", float),
              (cpa, r"Lb(\d+)", "BAcc", "Layers $L_b$", int), (cpa, r"Hb(\d+)", "BAcc", "Heads $H_b$", int),
              (cpa, r"M(\d+)", "BAcc", "Kernels $M$", int)]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.8))
    for ax, (df, pat, col, xl, cast) in zip(axes, panels):
        pts = _series(df, pat, cast)
        if pts:
            ax.plot([p[0] for p in pts], [p[1][col] for p in pts], "-o", color=ACCENT)
            ax.set_xticks([p[0] for p in pts])
        ax.set_xlabel(xl)
    axes[0].set_ylabel("GAcc (%)")
    axes[2].set_ylabel("BAcc (%)")
    fig.subplots_adjust(wspace=0.55)
    for ids, txt in (((0, 1), "(a)"), ((2, 3, 4), "(b)")):
        x0 = axes[ids[0]].get_position().x0
        x1 = axes[ids[-1]].get_position().x1
        fig.text((x0 + x1) / 2, -0.12, txt, ha="center", va="top", fontsize=8)
    return save(fig, out, "fig_sensitivity")


def load_attn(runs, name, pool):
    p = Path(runs) / name / "attn" / f"{pool}.npz"
    try:
        return dict(np.load(p, allow_pickle=True)) if p.exists() else None
    except (OSError, ValueError):
        return None


def layer_share_band(ax, att, color, label):
    s = np.asarray(att["layer_audio_share"], float)
    x = np.arange(s.shape[1])
    lo, hi = np.nanpercentile(s, [10, 90], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, np.nanmean(s, 0), color=color, label=label)


def fig_rq_audio(runs, out, backbone="minicpmo45", pool="test", thresholds=None, **kw):
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for name, color, label in ((f"{backbone}_zeroshot", GREYS[2], "Before training"), (f"{backbone}_cosar", ACCENT, "After training")):
        att = load_attn(runs, name, pool)
        if att and "layer_audio_share" in att:
            layer_share_band(a, att, color, label)
    a.set_xlabel("Layer")
    a.set_ylabel("Attention share on audio")
    if a.get_legend_handles_labels()[0]:
        a.legend(loc="upper left")
    sweep = {}
    for _, e in entries("fig:rq_audio", load_manifest()).iterrows():
        m = re.fullmatch(r"rho([\d.]+)", e["name"])
        rows = load_rows(runs, e["name"], pool, "cha") or load_rows(runs, e["name"], pool, "immediate")
        if m and rows:
            sweep[float(m.group(1))] = 100 * M.ari(rows)
    if sweep:
        xs = sorted(sweep)
        b.plot(xs, [sweep[x] for x in xs], "-o", color=ACCENT)
    th = thresholds if isinstance(thresholds, dict) else (load_json(thresholds) if thresholds else None)
    if th and "kappa" in th and th.get("gamma"):
        b.axvspan(th["kappa"], min(th["kappa"] / th["gamma"], 1.0), color=GREYS[3], alpha=0.3, lw=0)
    b.set_xlabel(r"Audio-necessary share $\rho$")
    b.set_ylabel("ARI (%)")
    sub_caption(a, "(a)")
    sub_caption(b, "(b)")
    return save(fig, out, "fig_rq_audio")


def reliability(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    xs = [p[idx == i].mean() for i in range(bins) if (idx == i).any()]
    ys = [y[idx == i].mean() for i in range(bins) if (idx == i).any()]
    ns = [(idx == i).sum() for i in range(bins) if (idx == i).any()]
    return xs, ys, ns


def cpa_gain(runs, pool, full="full", base="no_prior", tag="cha"):
    """(strata labels, gains in points) of BAcc: full minus no-prior, by n_amb and by |lag| quantile with edges fixed on the full run."""
    a, b = load_rows(runs, full, pool, tag), load_rows(runs, base, pool, tag)
    if not a or not b:
        return None
    edges = M.lag_quantile_edges(a)
    ba, bb = M.bacc(a, edges), M.bacc(b, edges)
    namb = [(k.replace("BAcc_namb", "").replace(">=", "\u2265"), 100 * (ba[k] - bb[k])) for k in [f"BAcc_namb{x}" for x in M.NAMB4] if k in ba]
    qs = [(f"Q{i}", 100 * (ba[f"BAcc_absq{i}"] - bb[f"BAcc_absq{i}"])) for i in range(1, 5) if f"BAcc_absq{i}" in ba]
    return namb, qs


def fig_rq_binding(runs, out, backbone="minicpmo45", pool="test", **kw):
    style()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1))
    a, b, c, d = axes
    att = load_attn(runs, f"{backbone}_cosar", pool)
    if att:
        for key, color, lw, lab in (("kernels", GREYS[2], 0.6, "Learned"), ("kernels_hat", ACCENT, 1.2, r"$\hat K$")):
            if key in att:
                k = np.atleast_2d(np.asarray(att[key], float))
                x = np.linspace(*LAG_RANGE, k.shape[1])
                for i, row in enumerate(k):
                    a.plot(x, row, color=color, lw=lw, label=lab if i == 0 else None)
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2)
        if "eta_null" in att and "offscreen_label" in att:
            xs, ys, ns = reliability(att["eta_null"], att["offscreen_label"])
            b.plot([0, 1], [0, 1], color=GREYS[3], lw=0.6)
            b.plot(xs, ys, "-o", color=ACCENT)
    a.set_xlabel(r"Lag $\Delta$ (s)")
    a.set_ylabel(r"Kernel $\psi$")
    b.set_xlabel("Null-slot mass")
    b.set_ylabel("Off-screen rate")
    g = cpa_gain(runs, pool)
    if g:
        for ax, vals in ((c, g[0]), (d, g[1])):
            ax.bar(range(len(vals)), [v for _, v in vals], color=ACCENT, width=0.6)
            ax.set_xticks(range(len(vals)), [k for k, _ in vals])
            ax.axhline(0, color=GREYS[1], lw=0.5)
    c.set_xlabel(r"Compatible candidates $n_{\mathrm{amb}}$")
    d.set_xlabel(r"Quantile of $|\Delta|$")
    c.set_ylabel(r"$\Delta$BAcc (points)")
    fig.subplots_adjust(wspace=0.6)
    for ax, t in zip(axes, "abcd"):
        sub_caption(ax, f"({t})", -0.36)
    return save(fig, out, "fig_rq_binding")


def stopping_points(rows):
    """Per row with a trace: (sound type, hazard crossing T_star - tau_q at the answer step, stopping time tau - tau_q)."""
    out = []
    for r in rows or []:
        tr = r.get("trace")
        if not tr or not r.get("anchor"):
            continue
        ts = next((s["T_star"] for s in reversed(tr) if s.get("T_star") is not None), None)
        if ts is not None:
            out.append((r["anchor"].get("type"), ts - r["tau_q"], r["tau"] - r["tau_q"]))
    return out


def offscreen_curves(rows, step=0.5, horizon=20.0):
    """Mean p_off against time since the query, for on-screen and off-screen members, from traces."""
    bins = np.arange(0, horizon + step, step)
    acc = {True: [[] for _ in bins], False: [[] for _ in bins]}
    for r in rows or []:
        if r.get("onscreen") is None:
            continue
        for s in r.get("trace") or []:
            if s.get("p_off") is None:
                continue
            i = int(round((s["t"] - r["tau_q"]) / step))
            if 0 <= i < len(bins):
                acc[bool(r["onscreen"])][i].append(s["p_off"])
    return bins, {k: np.array([np.mean(v) if v else np.nan for v in vs]) for k, vs in acc.items()}


def fixed_regret(rows_cha, rows_fixed, metric=M.twa_q):
    """TWAq(CHA) - TWAq(fixed d) in percent per timing (pass metric=M.twa for the TWA version);
    rows_fixed: {delay: rows}."""
    out = {}
    for t in TIMINGS:
        c = [r for r in rows_cha or [] if r["timing"] == t]
        if not c:
            continue
        out[t] = [(d, 100 * (metric(c) - metric([r for r in rs if r["timing"] == t]))) for d, rs in sorted(rows_fixed.items()) if rs]
    return out


def fig_timing(runs, out, backbone="minicpmo45", pool="test", **kw):
    style()
    main = f"{backbone}_cosar"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.2))
    cha = load_rows(runs, main, pool, "cha")
    pts = stopping_points(cha)
    if pts:
        xs, ys = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
        a.scatter(xs, ys, s=3, color=GREYS[3], lw=0)
        for ty in sorted({p[0] for p in pts}, key=str):
            sel = [(p[1], p[2]) for p in pts if p[0] == ty]
            a.scatter(*np.mean(sel, 0), s=14, color=ACCENT, lw=0, zorder=3)
        lim = [0, max(xs.max(), ys.max())]
        a.plot(lim, lim, color=GREYS[1], lw=0.5)
    a.set_xlabel(r"Hazard crossing $T^\star-\tau_q$ (s)")
    a.set_ylabel(r"Stopping time $\tau-\tau_q$ (s)")
    fixed = {int(t[5:]): load_rows(runs, main, pool, t) for t in FIXED_TAGS}
    for (t, vals), col in zip(fixed_regret(cha, fixed).items(), (GREYS[0], ACCENT, GREYS[2])):
        b.plot([v[0] for v in vals], [v[1] for v in vals], "-o", color=col, label=t)
    if b.get_legend_handles_labels()[0]:
        b.legend()
    b.set_xlabel("Fixed delay (s)")
    b.set_ylabel("TWAq regret (points)")
    bins, cur = offscreen_curves(cha)
    for k, col, lab in ((True, GREYS[2], "On-screen"), (False, ACCENT, "Off-screen")):
        if np.isfinite(cur[k]).any():
            c.plot(bins, cur[k], color=col, label=lab)
    if c.get_legend_handles_labels()[0]:
        c.legend()
    c.set_xlabel(r"Time since query (s)")
    c.set_ylabel("Off-screen posterior")
    for ax, t in zip((a, b, c), "abc"):
        sub_caption(ax, f"({t})")
    return save(fig, out, "fig_timing")


FIGURES = {"frontier": fig_frontier, "sensitivity": fig_sensitivity, "rq_audio": fig_rq_audio, "rq_binding": fig_rq_binding,
           "timing": fig_timing}


def make_figures(runs, out, which=None, **kw):
    return [FIGURES[w](runs, out, **kw) for w in (which or FIGURES)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/analysis/figures")
    ap.add_argument("--figures", default=None, help="comma-separated subset of " + ",".join(FIGURES))
    ap.add_argument("--backbone", default="minicpmo45")
    ap.add_argument("--pool", default="test")
    ap.add_argument("--thresholds", default=None)
    a = ap.parse_args(argv)
    paths = make_figures(a.runs, a.out, a.figures.split(",") if a.figures else None, backbone=a.backbone, pool=a.pool, thresholds=a.thresholds)
    print("wrote", *map(str, paths))


if __name__ == "__main__":
    main()
