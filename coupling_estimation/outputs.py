import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coupling_lib import *

ROOT = Path(__file__).resolve().parents[1]
RES = Path(__file__).resolve().parent / "results"
FIG = RES / "figure_data"
FIG.mkdir(parents=True, exist_ok=True)
a, s, dur, classes, verbs = load(ROOT / "data/raw")
C, V = len(classes), len(verbs)
trS, vaS = s[s.split == "train"].reset_index(drop=True), s[s.split == "val"].reset_index(drop=True)
trA, vaA = a[a.split == "train"].reset_index(drop=True), a[a.split == "val"].reset_index(drop=True)
L = lambda n: pickle.load(open(RES / (n + ".pkl"), "rb"))
fit, boot, vis = L("fit_sound"), L("boot"), L("fit_visual")
cv = json.load(open(RES / "cv_M.json"))
Ptr, Pva = fit["train"], fit["val"]
M = len(Ptr["mu"])
THR_DELAY, THR_ANT = 1.0, -0.5


def sd(S, A):
    return build(S.s.values, S.video_id.values, S.cid.values, A.s.values, A.video_id.values, A.vid_.values, -1, C, V)


def macro(med):
    return np.where(med > THR_DELAY, "delayed", np.where(med < THR_ANT, "anticipatory", "impact"))


def wquant(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return [float(x[o][np.searchsorted(cw, q)]) for q in qs]


def wskew(x, w):
    m = np.average(x, weights=w)
    v = np.average((x - m) ** 2, weights=w)
    return float(np.average((x - m) ** 3, weights=w) / v ** 1.5)


Dtr, Dva = sd(trS, trA), sd(vaS, vaA)
Etr = estep(Dtr, Ptr)
dens, dens_v = density(Ptr), density(Pva)
st, st_v = dstats(dens), dstats(dens_v)
mc = macro(st["median"])
mc_v = macro(st_v["median"])
n1 = np.bincount(Dtr["c"], (Dtr["n_raw"] > 0).astype(float), minlength=C)
nall = np.bincount(Dtr["c"], minlength=C)
nval = np.bincount(Dva["c"], minlength=C)
nval1 = np.bincount(Dva["c"], (Dva["n_raw"] > 0).astype(float), minlength=C)
pic = np.percentile(boot["pi"], [2.5, 97.5], axis=0)
medc = np.percentile(boot["med"], [2.5, 97.5], axis=0)
emp = []
cpair = Dtr["c"][Dtr["ai"]]
for c in range(C):
    m = cpair == c
    x, w = Dtr["lag"][m], Etr["gam"][m]
    if w.sum() < 1e-6:
        emp.append([np.nan] * 4)
        continue
    q = wquant(x, w, [0.1, 0.5, 0.9])
    emp.append(q + [wskew(x, w)])
emp = np.array(emp)
rows = pd.DataFrame(dict(
    sound_class=classes, macro_class=mc, n_train=nall, n_train_with_candidate=n1.astype(int), n_val=nval,
    median_lag=st["median"], q10=st["q10"], q90=st["q90"], skew=st["skew"],
    emp_q10=emp[:, 0], emp_median=emp[:, 1], emp_q90=emp[:, 2], emp_skew=emp[:, 3],
    pi_null=Ptr["pi"], pi_ci_lo=pic[0], pi_ci_hi=pic[1], median_ci_lo=medc[0], median_ci_hi=medc[1],
    pi_null_incl_empty=(Ptr["pi"] * n1 + (nall - n1)) / np.maximum(nall, 1),
    val_fit_median=st_v["median"], val_fit_q10=st_v["q10"], val_fit_q90=st_v["q90"], val_fit_pi_null=Pva["pi"], val_fit_macro=mc_v,
    weak_n=nall < 100))
rows = rows.sort_values("median_lag").reset_index(drop=True)
rows.round(4).to_csv(FIG / "coupling_per_class.csv", index=False)
rows.round(4).to_csv(RES / "coupling_per_class.csv", index=False)

ci = {}
ok = (nval >= 30) & (nall >= 30)
ok_idx = np.where(ok)[0]
ci["val_vs_train_classes_n"] = int(ok.sum())
ci["spearman_median"] = float(stats.spearmanr(st["median"][ok], st_v["median"][ok]).statistic)
ci["spearman_pi"] = float(stats.spearmanr(Ptr["pi"][ok], Pva["pi"][ok]).statistic)
ci["macro_agree"] = float((mc[ok] == mc_v[ok]).mean())
js = []
for c in ok_idx:
    p, q = dens[c] / dens[c].sum(), dens_v[c] / dens_v[c].sum()
    m = (p + q) / 2
    js.append(0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum())
ci["js_median"] = float(np.median(js))
ci["mean_median_abs_diff"] = float(np.mean(np.abs(st["median"][ok] - st_v["median"][ok])))
ci["val_ll_of_train_fit"] = fit["val_ll_of_train_fit"]
ci["val_ll_of_val_fit"] = Pva["ll"]
ci["train_ll"] = Ptr["ll"]
ci["train_ll_noq"] = fit["train_noq"]["ll"]
ci["train_ll_globalq0"] = fit["train_globalq0"]["ll"]
ci["pi_globalq0_classmean"] = float(fit["train_globalq0"]["pi"].mean())


def soundlevel_null(D, P):
    E = estep(D, P)
    m = D["n_raw"] > 0
    return float(E["null"][m].mean()), E


real_null, _ = soundlevel_null(Dtr, Ptr)
val_null, _ = soundlevel_null(Dva, Pva)
ci["sound_level_null_train"] = real_null
ci["sound_level_null_val_fit"] = val_null
ci["sound_level_null_val_with_train_fit"] = soundlevel_null(Dva, Ptr)[0]

shift = []
for k, v in fit["shift"].items():
    Ds = sd(shift_sounds(trS, dur, k), trA)
    sn, _ = soundlevel_null(Ds, v["P"])
    dfix = density(v["Pfix"])
    kl = lambda d: float(np.mean([(p / p.sum() * np.log(p / p.sum() * len(p))).sum() for p in d]))
    shift.append(dict(seed=k, ll=v["P"]["ll"], pi_classmean=float(v["P"]["pi"].mean()), pi_min=float(v["P"]["pi"].min()),
                      sound_level_null=sn, kl_uniform_fixedpi=kl(dfix), maxmin_fixedpi=float(np.median(dfix.max(1) / dfix.min(1))),
                      ll_fixedpi=v["Pfix"]["ll"]))
ci["shift"] = shift
kl = lambda d: float(np.mean([(p / p.sum() * np.log(p / p.sum() * len(p))).sum() for p in d]))
ci["real_kl_uniform"] = kl(dens)
ci["real_maxmin"] = float(np.median(dens.max(1) / dens.min(1)))
ci["cv"] = cv
ci["M"] = M
ci["kernels"] = dict(mu=Ptr["mu"].tolist(), beta_minus=Ptr["bm"].tolist(), beta_plus=Ptr["bp"].tolist())
ci["n_sounds_train"] = len(trS)
ci["n_sounds_val"] = len(vaS)
ci["frac_no_candidate_train"] = float((Dtr["n_raw"] == 0).mean())
ci["frac_no_candidate_val"] = float((Dva["n_raw"] == 0).mean())
ci["mean_candidates_train"] = float(Dtr["n_raw"].mean())
ci["thresholds"] = dict(delayed_median_gt=THR_DELAY, anticipatory_median_lt=THR_ANT)

mcount = {}
for m_ in ["impact", "delayed", "anticipatory"]:
    sel = mc == m_
    if sel.sum() == 0:
        mcount[m_] = None
        continue
    w = nall[sel].astype(float)
    mcount[m_] = dict(n_classes=int(sel.sum()), n_sounds=int(w.sum()),
                      median_lag_wmean=float(np.average(st["median"][sel], weights=w)),
                      median_lag_class_range=[float(st["median"][sel].min()), float(st["median"][sel].max())],
                      pi_wmean=float(np.average(Ptr["pi"][sel], weights=w)),
                      pi_class_range=[float(Ptr["pi"][sel].min()), float(Ptr["pi"][sel].max())],
                      q10_wmean=float(np.average(st["q10"][sel], weights=w)), q90_wmean=float(np.average(st["q90"][sel], weights=w)),
                      classes=[classes[i] for i in np.where(sel)[0]])
ci["macro"] = mcount
json.dump(ci, open(RES / "summary.json", "w"), indent=1)

# JSON for the figure
json.dump(dict(M=M, fit_split="train", window_s=W, kernels=dict(mu=Ptr["mu"].tolist(), beta_minus=Ptr["bm"].tolist(), beta_plus=Ptr["bp"].tolist()),
               classes=classes, alpha=Ptr["alpha"].round(5).tolist(), pi_null=Ptr["pi"].round(5).tolist(), macro_class=mc.tolist(),
               macro_rule=f"median of fitted p_Delta(.|c): > {THR_DELAY} s delayed; < {THR_ANT} s anticipatory; otherwise impact; no speech class in EPIC-Sounds",
               val_fit=dict(mu=Pva["mu"].tolist(), beta_minus=Pva["bm"].tolist(), beta_plus=Pva["bp"].tolist(), alpha=Pva["alpha"].round(5).tolist(), pi_null=Pva["pi"].round(5).tolist())),
          open(FIG / "coupling_fit.json", "w"))

# hazard curves
dgrid = np.round(np.arange(-W, W + 1e-9, 0.1), 3)
hz = []


def hazard(label, anchor, dens_row, pi, sign):
    cdf = np.cumsum(dens_row) * 0.01
    for d in dgrid:
        if sign < 0:
            f = float(np.interp(-d, GC, dens_row))
            Fd = 1 - float(np.interp(-d, GC, cdf, left=0, right=1))
        else:
            f = float(np.interp(d, GC, dens_row))
            Fd = float(np.interp(d, GC, cdf, left=0, right=1))
        S = pi + (1 - pi) * (1 - Fd)
        hz.append((anchor, label, d, f, S, (1 - pi) * f / S))


for c in range(C):
    hazard(classes[c], "sound", dens[c], Ptr["pi"][c], -1)
Pv = vis["train"]
densv = density(Pv)
nv = vis["n"]
for v in range(V):
    if nv[v] >= 100:
        hazard(verbs[v], "visual", densv[v], Pv["pi"][v], +1)
pd.DataFrame(hz, columns=["anchor", "label", "d", "f_D", "S_bar", "h_bar"]).round(5).to_csv(FIG / "hazard_curves.csv", index=False)

# visual-anchor summary
vs = dict(M=M, ll=Pv["ll"], pi_classmean_n100=float(Pv["pi"][nv >= 100].mean()),
          pi_wmean=float(np.average(Pv["pi"], weights=nv)),
          shift=[dict(ll=p["ll"], pi_wmean=float(np.average(p["pi"], weights=nv))) for p in vis["shift"]],
          val_pi_wmean=float(np.average(vis["val"]["pi"], weights=nv)), val_ll=vis["val"]["ll"])
stv = dstats(densv)
vdf = pd.DataFrame(dict(verb=verbs, n_train=nv, pi_silent=Pv["pi"], median_lag=stv["median"], q10=stv["q10"], q90=stv["q90"],
                        pi_silent_shift=np.mean([p["pi"] for p in vis["shift"]], axis=0), pi_silent_val_fit=vis["val"]["pi"]))
vdf[nv >= 100].sort_values("pi_silent").round(4).to_csv(FIG / "coupling_per_verb_visual_anchor.csv", index=False)
vs["verbs_lowest_pi"] = vdf[nv >= 100].sort_values("pi_silent").head(5)[["verb", "pi_silent"]].round(3).values.tolist()
vs["verbs_highest_pi"] = vdf[nv >= 100].sort_values("pi_silent").tail(5)[["verb", "pi_silent"]].round(3).values.tolist()
json.dump(vs, open(RES / "summary_visual.json", "w"), indent=1)

# H3 samples (sound anchor, train fit applied to every categorised sound with >=1 candidate)
recs = []
for S_, A_, D_ in ((trS, trA, Dtr), (vaS, vaA, Dva)):
    E = estep(D_, Ptr)
    pr = pd.DataFrame(dict(ai=D_["ai"], ci=D_["ci"], g=E["gam"]))
    top = pr.loc[pr.groupby("ai").g.idxmax()]
    for _, r in top.iterrows():
        i, j = int(r.ai), int(r.ci)
        recs.append(dict(video_id=S_.video_id[i], sound_onset_hms=hms(S_.s[i]), sound_class=S_["class"][i], sound_description=S_.description[i],
                         matched_action_narration=A_.narration[j], action_start_hms=hms(A_.s[j]), posterior=round(float(r.g), 4),
                         null_posterior=round(float(E["null"][i]), 4), macro=mc[S_.cid[i]]))
H = pd.DataFrame(recs)
H["bin"] = pd.cut(H.posterior, [-1, 0.3, 0.7, 2], labels=["low", "mid", "high"])
rng = np.random.default_rng(7)
alloc = {("impact", "high"): 6, ("impact", "mid"): 6, ("impact", "low"): 6, ("delayed", "high"): 6, ("delayed", "mid"): 5, ("delayed", "low"): 5,
         ("anticipatory", "high"): 5, ("anticipatory", "mid"): 5, ("anticipatory", "low"): 5}
parts = []
for (m_, b), k in alloc.items():
    pool = H[(H.macro == m_) & (H.bin == b)]
    parts.append(pool.sample(min(k, len(pool)), random_state=int(rng.integers(1e9))))
Hs = pd.concat(parts)
if len(Hs) < 50:
    rest = H[~H.index.isin(Hs.index)]
    Hs = pd.concat([Hs, rest.sample(50 - len(Hs), random_state=3)])
Hs["human_judgement"] = ""
cols = ["video_id", "sound_onset_hms", "sound_class", "sound_description", "matched_action_narration", "action_start_hms", "posterior", "null_posterior", "human_judgement"]
Hs[cols].to_csv(RES.parent / "H3_samples.csv", index=False)
print(Hs.groupby(["macro", "bin"], observed=True).size())
print(json.dumps(ci, indent=1)[:6000])
print(rows[["sound_class", "macro_class", "n_train", "median_lag", "q10", "q90", "skew", "pi_null", "pi_ci_lo", "pi_ci_hi"]].round(2).to_string())
