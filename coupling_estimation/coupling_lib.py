import numpy as np
import pandas as pd
from scipy.optimize import minimize

W = 8.0
T = 2 * W
DBIN = 0.05
EDGES = np.arange(-W, W + 1e-9, DBIN)
CENT = (EDGES[:-1] + EDGES[1:]) / 2
GRID = np.arange(-W, W + 1e-9, 0.01)
GC = (GRID[:-1] + GRID[1:]) / 2
BMIN, BMAX = 0.05, 3.0


def tsec(x):
    h, m, s = x.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def hms(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return "%02d:%02d:%06.3f" % (h, m, s)


def load(raw):
    a = pd.concat([pd.read_csv(raw / "epic100/EPIC_100_train.csv").assign(split="train"),
                   pd.read_csv(raw / "epic100/EPIC_100_validation.csv").assign(split="val")], ignore_index=True)
    a["s"] = a.start_timestamp.map(tsec)
    a["e"] = a.stop_timestamp.map(tsec)
    a = a[a.e > a.s].reset_index(drop=True)
    vc = pd.read_csv(raw / "epic100/EPIC_100_verb_classes.csv")
    a["vkey"] = a.verb_class.map(dict(zip(vc.id, vc.key)))
    s = pd.concat([pd.read_csv(raw / "epic_sounds/EPIC_Sounds_train.csv").assign(split="train"),
                   pd.read_csv(raw / "epic_sounds/EPIC_Sounds_validation.csv").assign(split="val")], ignore_index=True)
    s["s"] = s.start_timestamp.map(tsec)
    s["e"] = s.stop_timestamp.map(tsec)
    vids = set(a.video_id) & set(s.video_id)
    a = a[a.video_id.isin(vids)].reset_index(drop=True)
    s = s[s.video_id.isin(vids)].reset_index(drop=True)
    info = pd.read_csv(raw / "epic100/EPIC_100_video_info.csv").set_index("video_id")
    dur = info.loc[sorted(vids), "duration"]
    classes = sorted(s["class"].unique())
    s["cid"] = s["class"].map({c: i for i, c in enumerate(classes)})
    verbs = sorted(a.verb_class.unique())
    a["vid_"] = a.verb_class.map({v: i for i, v in enumerate(verbs)})
    vname = dict(zip(a.vid_, a.vkey))
    return a, s, dur, classes, [vname[i] for i in range(len(verbs))]


def shift_sounds(s, dur, seed):
    rng = np.random.default_rng(seed)
    out = []
    for vid, g in s.groupby("video_id"):
        D = dur[vid]
        off = rng.uniform(min(60.0, D / 4), max(D - 60.0, D * 3 / 4))
        g = g.copy()
        ln = g.e - g.s
        g["s"] = (g.s + off) % D
        g["e"] = g.s + ln
        out.append(g)
    return pd.concat(out, ignore_index=True)


def build(anch_t, anch_vid, anch_lab, cand_t, cand_vid, cand_lab, sgn, C, V, local_q0=True, kappa=20.0):
    """anchors: events whose source is sought; candidates: possible sources. lag = sgn*(cand - anchor)."""
    codes = {v: i for i, v in enumerate(sorted(set(anch_vid) | set(cand_vid)))}
    av = np.array([codes[v] for v in anch_vid])
    cv = np.array([codes[v] for v in cand_vid])
    ck = cv * 1e5 + cand_t
    order = np.argsort(ck)
    cks = ck[order]
    ak = av * 1e5 + anch_t
    lo = np.searchsorted(cks, ak - W, "left")
    hi = np.searchsorted(cks, ak + W, "right")
    n = hi - lo
    ai = np.repeat(np.arange(len(ak)), n)
    pos = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    ci = order[pos]
    lag = sgn * (cand_t[ci] - anch_t[ai])
    cl = cand_lab[ci]
    q0 = np.bincount(cl, minlength=V).astype(float) + 1.0
    q0 /= q0.sum()
    cnt = np.bincount(cv * V + cand_lab, minlength=len(codes) * V).reshape(len(codes), V) + kappa * q0
    q0v = cnt / cnt.sum(1, keepdims=True)
    q0p = q0v[av[ai], cl] if local_q0 else q0[cl]
    return dict(q0p=q0p, ig0=np.full(len(lag), T), ai=ai, ci=ci, lag=lag, cl=cl, c=np.asarray(anch_lab), n=np.maximum(n, 1), n_raw=n, vid=av,
                wt=np.ones(len(ak)), C=C, V=V, q0=q0, bin=np.clip(((lag + W) / DBIN).astype(int), 0, len(CENT) - 1))


def kern(x, mu, bm, bp):
    g = np.where(x[..., None] < mu, (x[..., None] - mu) / bm, -(x[..., None] - mu) / bp)
    Z = bm * (1 - np.exp(-(mu + W) / bm)) + bp * (1 - np.exp(-(W - mu) / bp))
    return np.exp(g) / Z


def kfit(weights, th0):
    def nll(th):
        mu, bm, bp = th
        g = np.where(CENT < mu, (CENT - mu) / bm, -(CENT - mu) / bp)
        Z = bm * (1 - np.exp(-(mu + W) / bm)) + bp * (1 - np.exp(-(W - mu) / bp))
        return -(weights * g).sum() + weights.sum() * np.log(Z)
    r = minimize(nll, th0, method="L-BFGS-B", bounds=[(-6, 6), (BMIN, BMAX), (BMIN, BMAX)])
    return r.x


def estep(D, P):
    ai, cp = D["ai"], D["c"][D["ai"]]
    f = kern(D["lag"], P["mu"], P["bm"], P["bp"])
    af = P["alpha"][cp] * f
    pc = af.sum(1) + 1e-300
    r = 1.0 if P.get("noq") else P["q"][cp, D["cl"]] / D["q0p"]
    w = (1 - P["pi"][cp]) * D["ig0"] / D["n"][ai] * pc * r
    A = len(D["c"])
    denom = P["pi"][D["c"]] + np.bincount(ai, w, minlength=A)
    gam = w / denom[ai]
    return dict(f=f, af=af, pc=pc, gam=gam, null=P["pi"][D["c"]] / denom, ll=np.log(denom), cp=cp)


def loglik(D, P, wt):
    E = estep(D, P)
    eff = wt * (D["n_raw"] > 0)
    return float((E["ll"] * eff).sum() / eff.sum())


def init_params(D, M, seed):
    rng = np.random.default_rng(seed)
    C, V = D["C"], D["V"]
    mu = np.sort(np.linspace(-2.5, 3.5, M) + rng.normal(0, 0.3, M))
    return dict(mu=mu, bm=np.full(M, 0.6), bp=np.full(M, 0.8), alpha=np.full((C, M), 1.0 / M) * rng.uniform(0.8, 1.2, (C, M)),
                pi=np.full(C, 0.3), q=np.tile(D["q0"], (C, 1)))


def em(D, M, P=None, iters=120, seed=0, tau_a=20.0, tau_p=10.0, lam=20.0, tol=2e-6, fit_q=True, verbose=False, fix_pi=None):
    C, V = D["C"], D["V"]
    P = init_params(D, M, seed) if P is None else {k: (v.copy() if hasattr(v, "copy") else v) for k, v in P.items()}
    P["alpha"] /= P["alpha"].sum(1, keepdims=True)
    if fix_pi is not None:
        P["pi"] = np.asarray(fix_pi, dtype=float).copy()
    eff = D["wt"] * (D["n_raw"] > 0)
    wp = eff[D["ai"]]
    cp = D["c"][D["ai"]]
    prev = -np.inf
    for it in range(iters):
        E = estep(D, P)
        ll = float((E["ll"] * eff).sum() / eff.sum())
        if verbose:
            print(it, ll)
        if ll - prev < tol and it > 3:
            break
        prev = ll
        gm = (E["gam"] / E["pc"])[:, None] * E["af"]
        Acm = np.stack([np.bincount(cp, gm[:, m] * wp, minlength=C) for m in range(M)], 1)
        ag = Acm.sum(0) / max(Acm.sum(), 1e-9)
        P["alpha"] = (Acm + tau_a * ag) / (Acm.sum(1, keepdims=True) + tau_a)
        Nc = np.bincount(D["c"], eff, minlength=C)
        Nul = np.bincount(D["c"], E["null"] * eff, minlength=C)
        pig = Nul.sum() / Nc.sum()
        if fix_pi is None:
            P["pi"] = np.clip((Nul + tau_p * pig) / (Nc + tau_p), 1e-4, 1 - 1e-4)
        if fit_q:
            cnt = np.bincount(cp * V + D["cl"], E["gam"] * wp, minlength=C * V).reshape(C, V)
            P["q"] = (cnt + lam * D["q0"]) / (cnt.sum(1, keepdims=True) + lam)
        for m in range(M):
            h = np.bincount(D["bin"], gm[:, m] * wp, minlength=len(CENT))
            if h.sum() > 1:
                P["mu"][m], P["bm"][m], P["bp"][m] = kfit(h, [P["mu"][m], P["bm"][m], P["bp"][m]])
    P["ll"] = ll
    return P


def best_em(D, M, seeds=(0, 1, 2), **kw):
    fits = [em(D, M, seed=s, **kw) for s in seeds]
    return max(fits, key=lambda p: p["ll"])


def density(P):
    """(C, len(GC)) fitted p_Delta(.|c) on the grid, normalised on [-W, W]."""
    f = kern(GC, P["mu"], P["bm"], P["bp"])
    d = P["alpha"] @ f.T
    return d / (d.sum(1, keepdims=True) * 0.01)


def dstats(dens):
    dx = 0.01
    cdf = np.cumsum(dens, 1) * dx
    q = lambda p: np.array([GC[np.searchsorted(r, p)] for r in cdf])
    m1 = (dens * GC).sum(1) * dx
    m2 = (dens * (GC - m1[:, None]) ** 2).sum(1) * dx
    m3 = (dens * (GC - m1[:, None]) ** 3).sum(1) * dx
    return dict(median=q(0.5), q10=q(0.1), q90=q(0.9), mean=m1, skew=m3 / m2 ** 1.5)


def subset_weights(D, mask):
    D2 = dict(D)
    D2["wt"] = mask.astype(float)
    return D2


def lag_baseline(Ds_list):
    """Pooled lag density of all candidate pairs under shifted sounds, smoothed; returns density on DBIN bins."""
    h = sum(np.bincount(D["bin"], minlength=len(CENT)) for D in Ds_list).astype(float)
    k = int(round(0.5 / DBIN)) | 1
    hp = np.pad(h, k // 2, mode="edge")
    h = np.convolve(hp, np.ones(k) / k, mode="valid")
    return h / (h.sum() * DBIN)


def set_g0(D, g0):
    D["ig0"] = 1.0 / g0[D["bin"]] if g0 is not None else np.full(len(D["lag"]), T)
