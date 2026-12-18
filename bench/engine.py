"""Shared construction engine for step 2 of SAVR-Bench (families F2 to F8; F1 has its own script).
Every group shares one clip and one question; members differ only in where the inserted sounds are placed, and every
member of a group carries the same assets, so the audio content is identical across members and only its timing
relative to the visible actions decides the answer. Conventions follow bench/step2_groups_f1.py: lag = sound onset
minus action onset; a sound is attributed to an action only if the Bayes binding posterior of Theorem 2 under the
fitted coupling is at least ETA_MIN and is the argmax, and its onset lies within [start - 0.5 s, end + 1 s] of the
action; a sound has no visible source ("null slot") if no compatible action is under way within 1 s of its onset and
no compatible action has lag density above NULL_FRAC of the class peak there."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coupling_estimation"))
sys.path.insert(0, str(ROOT / "bench"))
import coupling_lib as L  # noqa: E402
from materials import compatible  # noqa: E402

W = 8.0
R_MIN = 3.0
ETA_MIN = 0.6
NULL_FRAC = 0.1
CLIP_PAD = 10.0
GAP = 0.8
EXCLUDE = {"footstep", "background", "human", "drink / eat"}
NONE = "none of the visible actions"

PHRASE = {
    "beep": "the beep", "click": "the click", "open / close": "the opening or closing sound",
    "kettle / mixer / appliance": "the appliance noise", "sizzling / boiling": "the sizzling",
    "water": "the running water", "pour": "the pouring sound", "rustle": "the rustling",
    "scrub / scrape / scour / wipe": "the scrubbing sound", "stir / mix / whisk": "the stirring sound",
    "slide object": "the sliding sound", "cut / chop": "the chopping sound", "spray": "the spraying sound",
    "zip": "the zip sound", "kneading": "the kneading sound", "hoover / fan": "the fan noise",
}


def phrase(c):
    if c in PHRASE:
        return PHRASE[c]
    if "collision" in c:
        head = c.replace(" collision", "").replace("-only", "")
        return "the " + " or ".join(m.strip() for m in head.split("/")) + " clatter"
    return "the " + c + " sound"


def coarse(c):
    return "collision" if "collision" in c else c


class Engine:
    def __init__(self, split, seed=7, min_class_n=300, pool=None, fit_path=None):
        """split: EPIC split ("train" or "val"), or a pool name of bench/out/partition.json when `pool` (a set of
        video ids) is given; then anchors and asset sources are the pool's videos, whatever their EPIC split."""
        self.split = split
        self.rng = np.random.default_rng(seed)
        a, s, dur, classes, verbs = L.load(ROOT / "data/raw")
        nk = pd.read_csv(ROOT / "data/raw/epic100/EPIC_100_noun_classes.csv").set_index("id").key
        a["nkey"] = a.noun_class.map(nk)
        self.classes, self.dur = classes, dur
        self.fit = fit = pickle.load(open(fit_path or ROOT / "coupling_estimation/results/fit_sound.pkl", "rb"))["train"]
        q0 = np.bincount(a.vid_, minlength=len(verbs)) + 1.0
        self.ratio = fit["q"] / (q0 / q0.sum())[None, :]
        self.grid = np.linspace(-W, W, 1601)
        dens = np.stack([self.pdens(c, self.grid) for c in range(len(classes))])
        self.peak = dens.max(1)
        cdf = np.cumsum(dens, 1)
        self.cdf = cdf / cdf[:, -1:]
        ncls = s[s.split == "train"]["class"].value_counts()
        self.use = [classes.index(k) for k, n in ncls.items() if n >= min_class_n and k not in EXCLUDE]
        ina = a.video_id.isin(pool) if pool is not None else a.split == split
        ins = s.video_id.isin(pool) if pool is not None else s.split == split
        self.A = a[ina]
        self.S = s[ins]
        self.bank = {c: s[ins & (s.cid == c) & (s.e - s.s >= 0.3) & (s.e - s.s <= 2.5)] for c in self.use}

    def restrict(self, vids):
        """Use only these videos, as anchors and as asset sources (e.g. videos already available locally)."""
        vids = set(vids)
        self.A = self.A[self.A.video_id.isin(vids)]
        self.bank = {c: b[b.video_id.isin(vids)] for c, b in self.bank.items()}

    def cid(self, name):
        return self.classes.index(name)

    def pdens(self, c, x):
        return L.kern(np.atleast_1d(np.asarray(x, float)), self.fit["mu"], self.fit["bm"], self.fit["bp"]) @ self.fit["alpha"][c]

    def lag_q(self, c, q):
        return float(np.interp(q, self.cdf[c], self.grid))

    def sample_lag(self, c, lo=-W, hi=W):
        p = self.pdens(c, self.grid) * ((self.grid >= lo) & (self.grid <= hi))
        return float(self.rng.choice(self.grid, p=p / p.sum())) if p.sum() > 0 else None

    def compat(self, c, acts):
        name = self.classes[c]
        return (self.ratio[c, acts.vid_.values] >= R_MIN) & acts.nkey.map(lambda k: compatible(name, k)).values

    def compat_one(self, c, act):
        return self.ratio[c, act.vid_] >= R_MIN and compatible(self.classes[c], act.nkey)

    def posterior(self, c, t, ga):
        near = ga[(ga.s >= t - W) & (ga.s <= t + W)]
        if len(near) == 0:
            return {}, 1.0
        lam = (np.log(self.ratio[c, near.vid_.values]) + np.log(self.pdens(c, t - near.s.values) + 1e-12)
               + np.log((1 - self.fit["pi"][c]) * 2 * W / len(near)))
        z = np.exp(lam)
        den = self.fit["pi"][c] + z.sum()
        return dict(zip(near.index, z / den)), self.fit["pi"][c] / den

    def identifiable(self, c, src, t, ga):
        eta, _ = self.posterior(c, t, ga)
        return eta.get(src, 0) >= ETA_MIN and max(eta, key=eta.get) == src, round(float(eta.get(src, 0)), 3)

    def null_ok(self, c, t, ga, exclude=()):
        comp = ga[self.compat(c, ga) & ~ga.index.isin(list(exclude))]
        if np.any((comp.s.values - 1.0 <= t) & (comp.e.values + 1.0 >= t)):
            return False
        comp = comp[(comp.s >= t - W) & (comp.s <= t + W)]
        return len(comp) == 0 or self.pdens(c, t - comp.s.values).max() < NULL_FRAC * self.peak[c]

    def real_clear(self, cs, vid, c0, c1):
        sv = self.S[self.S.video_id == vid]
        return not np.any(sv.cid.isin(cs).values & (sv.s.values >= c0 - W) & (sv.s.values <= c1 + W))

    def asset(self, c, part, max_dur=2.5):
        pool = self.bank[c]
        pool = pool[~pool.video_id.str.startswith(part) & (pool.e - pool.s <= max_dur)]
        if len(pool) == 0:
            return None
        r = pool.iloc[int(self.rng.integers(len(pool)))]
        return dict(video_id=r.video_id, s=float(r.s), e=float(r.e), cls=self.classes[c], description=str(r.description))

    def n_amb(self, t, ga):
        return int(((ga.s >= t - W) & (ga.s <= t + W)).sum())

    def tau_off(self, c, t, c1):
        return round(min(c1, t + max(0.0, -self.lag_q(c, 0.05)) + 0.5), 3)

    def slots(self, c, ga, lo, hi, n, sep, avoid=(), tries=200):
        """n onsets in [lo, hi], pairwise at least sep apart and at least sep from every time in avoid, all null slots for c."""
        out = []
        for _ in range(tries):
            if len(out) == n:
                break
            if hi <= lo:
                return None
            t = float(self.rng.uniform(lo, hi))
            if all(abs(t - u) >= sep for u in list(out) + list(avoid)) and self.null_ok(c, t, ga):
                out.append(round(t, 3))
        return sorted(out) if len(out) == n else None

    def group(self, fam, vid, c0, c1, question, options, assets, members, **extra):
        return dict(family=fam, split=self.split, video_id=vid, participant=vid.split("_")[0],
                    clip=[round(c0, 3), round(c1, 3)], question=question, options=options, assets=assets,
                    members=members, **extra)

    def clip_of(self, ga, c0, c1):
        return ga[(ga.s >= c0) & (ga.s <= c1)]

    @staticmethod
    def unique(clip, narr):
        return int((clip.narration == narr).sum()) == 1
