import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coupling_lib import *

ROOT = Path(__file__).resolve().parents[1]
RES = Path(__file__).resolve().parent / "results"
RES.mkdir(exist_ok=True)
stage = sys.argv[1]
a, s, dur, classes, verbs = load(ROOT / "data/raw")
C, V = len(classes), len(verbs)
trS, vaS = s[s.split == "train"].reset_index(drop=True), s[s.split == "val"].reset_index(drop=True)
trA, vaA = a[a.split == "train"].reset_index(drop=True), a[a.split == "val"].reset_index(drop=True)


def sound_anchor(S, A, **kw):
    return build(S.s.values, S.video_id.values, S.cid.values, A.s.values, A.video_id.values, A.vid_.values, -1, C, V, **kw)


def visual_anchor(S, A, **kw):
    return build(A.s.values, A.video_id.values, A.vid_.values, S.s.values, S.video_id.values, S.cid.values, +1, V, C, **kw)


def save(name, obj):
    pickle.dump(obj, open(RES / (name + ".pkl"), "wb"))


def load_(name):
    return pickle.load(open(RES / (name + ".pkl"), "rb"))


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


if stage == "cv":
    D = sound_anchor(trS, trA)
    log("sounds", len(trS), "with >=1 candidate", int((D["n_raw"] > 0).sum()), "pairs", len(D["ai"]))
    vids = np.unique(D["vid"])
    rng = np.random.default_rng(0)
    fold_of = dict(zip(vids, rng.permutation(len(vids)) % 5))
    fold = np.array([fold_of[v] for v in D["vid"]])
    rows = []
    for M in range(2, 7):
        lls = []
        for k in range(5):
            Dk = subset_weights(D, fold != k)
            P = best_em(Dk, M, seeds=(0, 1))
            lls.append(loglik(D, P, (fold == k).astype(float)))
        rows.append(dict(M=M, mean=float(np.mean(lls)), se=float(np.std(lls, ddof=1) / np.sqrt(5)), folds=lls))
        log(rows[-1])
    json.dump(rows, open(RES / "cv_M.json", "w"), indent=1)

if stage == "fit":
    M = int(sys.argv[2])
    out = {}
    Dtr = sound_anchor(trS, trA)
    Dva = sound_anchor(vaS, vaA)
    Ptr = best_em(Dtr, M, seeds=(0, 1, 2, 3), iters=250)
    out["train"] = Ptr
    out["val_ll_of_train_fit"] = loglik(Dva, Ptr, np.ones(len(Dva["c"])))
    Pva = best_em(Dva, M, seeds=(0, 1, 2, 3), iters=250)
    out["val"] = Pva
    out["train_ll_of_val_fit"] = loglik(Dtr, Pva, np.ones(len(Dtr["c"])))
    log("train ll", Ptr["ll"], "val ll (train fit)", out["val_ll_of_train_fit"], "val-only fit ll", Pva["ll"])
    out["train_noq"] = em(Dtr, M, P={**Ptr, "noq": True}, fit_q=False, iters=250)
    Dg = sound_anchor(trS, trA, local_q0=False)
    out["train_globalq0"] = best_em(Dg, M, seeds=(0, 1), iters=250)
    out["train_pi_ll"] = Ptr["ll"]
    sh = {}
    for sd in range(3):
        Ss = shift_sounds(trS, dur, sd)
        Ds = sound_anchor(Ss, trA)
        Pn = best_em(Ds, M, seeds=(0, 1), iters=250)
        Pfix = em(Ds, M, fix_pi=Ptr["pi"], iters=250)
        sh[sd] = dict(P=Pn, Pfix=Pfix)
        log("shift", sd, Pn["ll"], Pn["pi"].mean())
    out["shift"] = sh
    save("fit_sound", out)

if stage == "boot":
    M = int(sys.argv[2])
    B = int(sys.argv[3])
    out = load_("fit_sound")
    Ptr = out["train"]
    Dtr = sound_anchor(trS, trA)
    vids = np.unique(Dtr["vid"])
    rng = np.random.default_rng(1)
    pis, meds = [], []
    for b in range(B):
        cnt = np.bincount(rng.choice(vids, len(vids)), minlength=vids.max() + 1)
        Db = dict(Dtr)
        Db["wt"] = cnt[Dtr["vid"]].astype(float)
        Pb = em(Db, M, P=Ptr, iters=40)
        pis.append(Pb["pi"])
        meds.append(dstats(density(Pb))["median"])
        if b % 10 == 0:
            log("boot", b)
    save("boot", dict(pi=np.array(pis), med=np.array(meds)))

if stage == "visual":
    M = int(sys.argv[2])
    Dtr = visual_anchor(trS, trA)
    Pv = best_em(Dtr, M, seeds=(0, 1, 2), iters=250)
    log("visual-anchor ll", Pv["ll"], "mean pi", Pv["pi"].mean())
    sh = []
    for sd in range(3):
        Ds = visual_anchor(shift_sounds(trS, dur, sd), trA)
        Pn = best_em(Ds, M, seeds=(0, 1), iters=250)
        sh.append(Pn)
        log("visual shift", sd, Pn["ll"], Pn["pi"].mean())
    Dva = visual_anchor(vaS, vaA)
    Pva = best_em(Dva, M, seeds=(0, 1, 2), iters=250)
    save("fit_visual", dict(train=Pv, shift=sh, val=Pva, n=np.bincount(Dtr["c"], minlength=V)))
