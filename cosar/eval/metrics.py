"""Evaluation suite of Section 5.2. Every function takes prediction rows (dicts written by infer/algorithm1.py:
gid, family, k, timing, answer_true, answer_pred, tau_q, tau_ev, tau, onscreen, none_letter, lag, n_amb, probs).

Acc     per-item accuracy.
GAcc    Eq. (gacc): a group (gid, timing) counts only if all its members are correct.
ARI     Eq. (ari): mean over groups of the share of member pairs with different predicted answers.
MuteGap Acc - Acc_mute.
BAcc    accuracy on the on-screen members of F1 and F2, by strata of |lag| quantile, lag sign and n_amb.
Off-F1  F1 of answering 'no visible source' (positive = the source is not visible), families with such an option.
Off-ECE expected calibration error of the probability of the 'no visible source' option.
PR      P(tau < tau_ev).
TWA     Eq. (twa): E[1[correct] 1[tau >= tau_ev] exp(-(tau - tau_ev) / T_c)].
TWAq    as TWA, with the delay counted from max(tau_q, tau_ev), the earliest time an evidence-complete answer is possible.
AULC    area under the upper envelope of the accuracy-latency curve traced by a sweep, normalised to [0, 1]."""
import math
from collections import defaultdict
from itertools import combinations

import numpy as np

BINDING = ("F1", "F2")
LETTERS = "ABCDEFGH"


def _correct(r):
    return float(r["answer_pred"] == r["answer_true"])


def acc(rows):
    return float(np.mean([_correct(r) for r in rows])) if rows else float("nan")


def groups_of(rows, extra_keys=()):
    by = defaultdict(list)
    for r in rows:
        by[(r["gid"], r.get("timing"), *[r.get(k) for k in extra_keys])].append(r)
    return by


def _complete(members, K=None):
    ks = {m["k"] for m in members}
    return K is None or len(ks) == K


def gacc(rows, group_sizes=None):
    """group_sizes: optional {gid: K}; groups with missing members are skipped."""
    vals = []
    for key, ms in groups_of(rows).items():
        if not _complete(ms, (group_sizes or {}).get(key[0])):
            continue
        vals.append(float(all(_correct(m) for m in ms)))
    return float(np.mean(vals)) if vals else float("nan")


def ari(rows, group_sizes=None):
    vals = []
    for key, ms in groups_of(rows).items():
        if len(ms) < 2 or not _complete(ms, (group_sizes or {}).get(key[0])):
            continue
        pairs = list(combinations(ms, 2))
        vals.append(np.mean([float(a["answer_pred"] != b["answer_pred"]) for a, b in pairs]))
    return float(np.mean(vals)) if vals else float("nan")


def mute_gap(rows, rows_mute):
    """Acc - Acc_mute over the (gid, k, timing) rows present in both runs, so a muted run on a subset of timings pairs up."""
    key = lambda r: (r.get("gid"), r.get("k"), r.get("timing"))
    km = {key(r) for r in rows_mute}
    kr = {key(r) for r in rows}
    return acc([r for r in rows if key(r) in km]) - acc([r for r in rows_mute if key(r) in kr])


def binding_rows(rows):
    return [r for r in rows if r["family"] in BINDING and r.get("onscreen") and r.get("lag") is not None]


def lag_quantile_edges(rows, q=4):
    lags = np.abs([r["lag"] for r in binding_rows(rows)])
    return np.quantile(lags, np.linspace(0, 1, q + 1)) if len(lags) else np.zeros(q + 1)


def namb_bin(n):
    if n is None:
        return "na"
    return "1" if n <= 1 else ("2" if n == 2 else ">=3")


NAMB4 = ("<=2", "3-4", "5-6", ">=7")


def namb_bin4(n):
    """Four strata of similar size on test_sub, where 92% of on-screen binding members have n_amb >= 3."""
    if n is None:
        return "na"
    return "<=2" if n <= 2 else ("3-4" if n <= 4 else ("5-6" if n <= 6 else ">=7"))


def bacc(rows, edges=None):
    """Overall binding accuracy and its strata. edges: |lag| quantile edges (fix them on the test set of the main
    model so that all methods share the same strata)."""
    br = binding_rows(rows)
    out = dict(BAcc=acc(br), n_binding=len(br))
    if not br:
        return out
    edges = lag_quantile_edges(rows) if edges is None else np.asarray(edges)
    q = np.searchsorted(edges[1:-1], [abs(r["lag"]) for r in br], side="right")
    for i in range(len(edges) - 1):
        out[f"BAcc_absq{i + 1}"] = acc([r for r, qi in zip(br, q) if qi == i])
    out["BAcc_pos"] = acc([r for r in br if r["lag"] >= 0])
    out["BAcc_neg"] = acc([r for r in br if r["lag"] < 0])
    for b in ("1", "2", ">=3"):
        out[f"BAcc_namb{b}"] = acc([r for r in br if namb_bin(r.get("n_amb")) == b])
    for b in NAMB4:
        out[f"BAcc_namb{b}"] = acc([r for r in br if namb_bin4(r.get("n_amb")) == b])
    out["BAcc_namb>=5"] = acc([r for r in br if (r.get("n_amb") or 0) >= 5])
    out["BAcc_nearest_wrong"] = acc([r for r in br if r.get("nearest_is_wrong")])
    return out


def _offscreen_rows(rows):
    return [r for r in rows if r.get("none_letter")]


def off_f1(rows):
    rs = _offscreen_rows(rows)
    tp = sum(1 for r in rs if r["answer_pred"] == r["none_letter"] and r.get("onscreen") is False)
    fp = sum(1 for r in rs if r["answer_pred"] == r["none_letter"] and r.get("onscreen") is not False)
    fn = sum(1 for r in rs if r["answer_pred"] != r["none_letter"] and r.get("onscreen") is False)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")


def p_offscreen(r, source="option"):
    """Predicted probability that the source is not visible: the probability of the 'none' option, or the CHA
    posterior pi/S recorded at the answer step (source='cha')."""
    if source == "cha" and r.get("p_off") is not None:
        return float(r["p_off"])
    if r.get("probs") is None:
        return float(r["answer_pred"] == r["none_letter"])
    return float(r["probs"][LETTERS.index(r["none_letter"])])


def ece(scores, labels, n_bins=10):
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    if not len(s):
        return float("nan")
    b = np.minimum((s * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(s[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(n_bins) if (b == i).any()))


def off_ece(rows, n_bins=10, source="option"):
    rs = _offscreen_rows(rows)
    return ece([p_offscreen(r, source) for r in rs], [float(r.get("onscreen") is False) for r in rs], n_bins)


def premature_rate(rows):
    return float(np.mean([float(r["tau"] < r["tau_ev"] - 1e-6) for r in rows])) if rows else float("nan")


def twa(rows, T_c=3.0):
    v = [_correct(r) * float(r["tau"] >= r["tau_ev"] - 1e-6) * math.exp(-max(r["tau"] - r["tau_ev"], 0.0) / T_c) for r in rows]
    return float(np.mean(v)) if v else float("nan")


def twa_q(rows, T_c=3.0):
    v = [_correct(r) * float(r["tau"] >= r["tau_ev"] - 1e-6)
         * math.exp(-max(r["tau"] - max(r["tau_q"], r["tau_ev"]), 0.0) / T_c) for r in rows]
    return float(np.mean(v)) if v else float("nan")


def mean_latency(rows):
    return float(np.mean([r["tau"] - r["tau_q"] for r in rows])) if rows else float("nan")


def aulc(points, L_max=10.0, n=2001):
    """points: (mean latency, accuracy) pairs of a sweep. The curve is the upper envelope acc(x) = max accuracy of the
    points with latency <= x (0 before the first point); AULC = (1 / L_max) * integral over [0, L_max]."""
    pts = sorted((float(x), float(y)) for x, y in points)
    xs = np.linspace(0, L_max, n)
    ys = np.zeros(n)
    best = 0.0
    j = 0
    for i, x in enumerate(xs):
        while j < len(pts) and pts[j][0] <= x + 1e-12:
            best = max(best, pts[j][1])
            j += 1
        ys[i] = best
    return float(np.trapezoid(ys, xs) / L_max)


def summarize(rows, rows_mute=None, T_c=3.0, edges=None, group_sizes=None):
    out = dict(n=len(rows), Acc=acc(rows), GAcc=gacc(rows, group_sizes), ARI=ari(rows, group_sizes), PR=premature_rate(rows),
               TWA=twa(rows, T_c), TWAq=twa_q(rows, T_c), latency=mean_latency(rows), OffF1=off_f1(rows), OffECE=off_ece(rows))
    out.update(bacc(rows, edges))
    if rows_mute is not None:
        out["MuteGap"] = mute_gap(rows, rows_mute)
    return out


def by(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r.get(key)].append(r)
    return dict(d)


def bootstrap(rows, fn, n=1000, seed=0, unit="gid"):
    """Percentile 95% interval of fn(rows) resampling groups (or another unit) with replacement."""
    rng = np.random.default_rng(seed)
    units = by(rows, unit)
    keys = list(units)
    vals = []
    for _ in range(n):
        pick = rng.integers(len(keys), size=len(keys))
        rs = []
        for i, kk in enumerate(pick):
            rs += [dict(r, gid=f"{r['gid']}#{i}") for r in units[keys[kk]]]
        vals.append(fn(rs))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def bootstrap_many(rows, fns, n=1000, seed=0, unit="gid"):
    """Like bootstrap, for several metrics on the same resamples: {name: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    units = by(rows, unit)
    keys = list(units)
    vals = {name: [] for name in fns}
    for _ in range(n):
        pick = rng.integers(len(keys), size=len(keys))
        rs = []
        for i, kk in enumerate(pick):
            rs += [dict(r, gid=f"{r['gid']}#{i}") for r in units[keys[kk]]]
        for name, fn in fns.items():
            vals[name].append(fn(rs))
    return {name: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for name, v in vals.items()}


def bootstrap_paired(rows_a, rows_b, fns, n=1000, seed=0, unit="gid"):
    """Difference fn(A) - fn(B) on the units both runs share, with a paired percentile 95% interval (the same
    resampled units for A and B): {name: (diff, lo, hi)}."""
    ua, ub = by(rows_a, unit), by(rows_b, unit)
    keys = [k for k in ua if k in ub]
    full_a = [r for k in keys for r in ua[k]]
    full_b = [r for k in keys for r in ub[k]]
    point = {name: fn(full_a) - fn(full_b) for name, fn in fns.items()}
    rng = np.random.default_rng(seed)
    vals = {name: [] for name in fns}
    for _ in range(n):
        pick = rng.integers(len(keys), size=len(keys))
        ra, rb = [], []
        for i, kk in enumerate(pick):
            ra += [dict(r, gid=f"{r['gid']}#{i}") for r in ua[keys[kk]]]
            rb += [dict(r, gid=f"{r['gid']}#{i}") for r in ub[keys[kk]]]
        for name, fn in fns.items():
            vals[name].append(fn(ra) - fn(rb))
    return {name: (float(point[name]), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for name, v in vals.items()}
