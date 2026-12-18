import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coupling_lib import *
ROOT = Path(__file__).resolve().parents[1]
RES = Path(__file__).resolve().parent / "results"
a, s, dur, classes, verbs = load(ROOT / "data/raw")
C, V = len(classes), len(verbs)
trS, trA = s[s.split == "train"].reset_index(drop=True), a[a.split == "train"].reset_index(drop=True)
D = build(trS.s.values, trS.video_id.values, trS.cid.values, trA.s.values, trA.video_id.values, trA.vid_.values, -1, C, V)
fit = pickle.load(open(RES / "fit_sound.pkl", "rb"))
P6 = fit["train"]
st6 = dstats(density(P6))
n = np.bincount(D["c"], minlength=C)
mac = lambda m: np.where(m > 1.0, "delayed", np.where(m < -0.5, "anticipatory", "impact"))
out = {}
P4 = best_em(D, 4, seeds=(0, 1, 2), iters=250)
st4 = dstats(density(P4))
big = n >= 300
out["M4"] = dict(ll=P4["ll"], spearman_median=float(pd.Series(st4["median"][big]).corr(pd.Series(st6["median"][big]), method="spearman")),
                 macro_agree=float((mac(st4["median"]) == mac(st6["median"]))[big].mean()), n_big=int(big.sum()),
                 pi_corr=float(np.corrcoef(P4["pi"][big], P6["pi"][big])[0, 1]),
                 macro_counts={k: int((mac(st4["median"]) == k).sum()) for k in ["impact", "delayed", "anticipatory"]},
                 delayed=[classes[i] for i in np.where(mac(st4["median"]) == "delayed")[0]], antic=[classes[i] for i in np.where(mac(st4["median"]) == "anticipatory")[0]])
Pn = fit["train_noq"]
stn = dstats(density(Pn))
E = estep(D, Pn)
m = D["n_raw"] > 0
out["timing_only"] = dict(ll=Pn["ll"], sound_level_null=float(E["null"][m].mean()), spearman_median=float(pd.Series(stn["median"][big]).corr(pd.Series(st6["median"][big]), method="spearman")),
                          macro_agree=float((mac(stn["median"]) == mac(st6["median"]))[big].mean()),
                          medians={classes[i]: round(float(stn["median"][i]), 2) for i in np.argsort(-n)[:8]})
for lo in (0.5, 1.0, 1.5):
    out["thr_delay_%.1f" % lo] = [classes[i] for i in np.where(st6["median"] > lo)[0]]
big_rows = pd.read_csv(RES / "coupling_per_class.csv")
b = big_rows[big_rows.n_train >= 300]
out["n300"] = {k: dict(n_classes=int((b.macro_class == k).sum()), median_range=[float(g.median_lag.min()), float(g.median_lag.max())], pi_range=[float(g.pi_null.min()), float(g.pi_null.max())],
                       median_wmean=float(np.average(g.median_lag, weights=g.n_train)), pi_wmean=float(np.average(g.pi_null, weights=g.n_train))) for k, g in b.groupby("macro_class")}
out["n300"]["all"] = dict(n_classes=len(b), pi_min=float(b.pi_null.min()), pi_max=float(b.pi_null.max()), pi_median=float(b.pi_null.median()), q10_med=float(b.q10.median()), q90_med=float(b.q90.median()))
out["sound_share_covered_by_n300"] = float(b.n_train.sum() / n.sum())
print(json.dumps(out, indent=1))
json.dump(out, open(RES / "sensitivity.json", "w"), indent=1)
