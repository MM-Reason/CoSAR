"""Step 2 of the SAVR-Bench pipeline for family F1 (sound -> source binding), metadata only. v1 (2026-12-07).
For a sound class c and content-compatible actions with different object classes in one clip, build a minimal
contrast group whose members share (V, Q): the same sound inserted after A, after B, after a third compatible
action D when one exists, or with no visible source. Lags are sampled from p_hat(.|c). An on-screen member is kept
only if the Bayes binding posterior of Theorem 2 under the fitted coupling (all annotated actions within +-8 s) is
at least ETA_MIN on the constructed label and is the argmax. The off-screen member is placed where no compatible
action has lag density above NULL_FRAC of the peak, a construction criterion that does not rely on pi_hat, which
the H3 check showed to be inflated. Compatibility = verb ratio q(v|c)/q0(v) >= R_MIN and, for collision classes,
a held-object material of the class (bench/materials.py). Footsteps are excluded: in egocentric video the source
(the wearer walking) is not visible, and H3 could not verify any of the 15 footstep matches.
Sound assets are EPIC-Sounds events of class c from other participants. Audio rendering is step2_render.py."""
import argparse
import json
import pickle
import sys
from collections import Counter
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
P_HARD = 0.7
PAIR_GAP = (1.5, 8.0)
CLIP_PAD = 10.0
PER_VIDEO_CLASS = 3
EXCLUDE = {"footstep", "background"}
NONE = "none of the visible actions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--min_class_n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "bench/out/f1v1_groups_val.jsonl")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    a, s, dur, classes, verbs = L.load(ROOT / "data/raw")
    nk = pd.read_csv(ROOT / "data/raw/epic100/EPIC_100_noun_classes.csv").set_index("id").key
    a["nkey"] = a.noun_class.map(nk)
    fit = pickle.load(open(ROOT / "coupling_estimation/results/fit_sound.pkl", "rb"))["train"]
    q0 = np.bincount(a.vid_, minlength=len(verbs)) + 1.0
    q0 /= q0.sum()
    ratio = fit["q"] / q0[None, :]
    grid = np.linspace(-W, W, 1601)

    def pdens(c, x):
        return L.kern(np.atleast_1d(np.asarray(x, float)), fit["mu"], fit["bm"], fit["bp"]) @ fit["alpha"][c]

    peak = {c: pdens(c, grid).max() for c in range(len(classes))}

    def sample_lag(c):
        p = pdens(c, grid)
        return float(rng.choice(grid, p=p / p.sum()))

    def posterior(c, t, acts):
        near = acts[(acts.s >= t - W) & (acts.s <= t + W)]
        if len(near) == 0:
            return {}, 1.0
        lam = (np.log(ratio[c, near.vid_.values]) + np.log(pdens(c, t - near.s.values) + 1e-12)
               + np.log((1 - fit["pi"][c]) * 2 * W / len(near)))
        z = np.exp(lam)
        den = fit["pi"][c] + z.sum()
        return dict(zip(near.index, z / den)), fit["pi"][c] / den

    def place_onscreen(c, src, comp, ga, c0, c1):
        ok = []
        for _ in range(30):
            lag = sample_lag(c)
            t = comp.s[src] + lag
            if not c0 + 1 <= t <= c1 - 1:
                continue
            eta, eta0 = posterior(c, t, ga)
            if eta.get(src, 0) >= ETA_MIN and max(eta, key=eta.get) == src:
                nearest = (ga.s - t).abs().idxmin()
                ok.append(dict(label=comp.narration[src], t_insert=round(t, 3), lag=round(lag, 3),
                               source_s=round(float(comp.s[src]), 3), eta=round(float(eta[src]), 3),
                               eta_null=round(float(eta0), 3), nearest_is_wrong=bool(nearest != src)))
        if not ok:
            return None
        hard = [m for m in ok if m["nearest_is_wrong"]]
        if hard and rng.random() < P_HARD:
            return hard[int(rng.integers(len(hard)))]
        return ok[int(rng.integers(len(ok)))]

    ncls = s[s.split == "train"]["class"].value_counts()
    use = [classes.index(k) for k, n in ncls.items()
           if n >= args.min_class_n and ratio[classes.index(k)].max() >= R_MIN and k not in EXCLUDE]
    A = a[a.split == args.split]
    S = s[s.split == args.split]
    bank = {c: s[(s.split == args.split) & (s.cid == c) & (s.e - s.s >= 0.3) & (s.e - s.s <= 2.5)] for c in use}
    stats, groups = Counter(), []
    for vid, ga in A.groupby("video_id"):
        part = vid.split("_")[0]
        sv = S[S.video_id == vid]
        for c in use:
            cname = classes[c]
            mask = (ratio[c, ga.vid_.values] >= R_MIN) & ga.nkey.map(lambda k: compatible(cname, k)).values
            comp = ga[mask]
            if len(comp) < 2:
                continue
            assets = bank[c][~bank[c].video_id.str.startswith(part)]
            if len(assets) == 0:
                continue
            real_c = sv[sv.cid == c].s.values
            pairs = [(i, j) for i in comp.index for j in comp.index
                     if comp.s[i] < comp.s[j] and PAIR_GAP[0] <= comp.s[j] - comp.s[i] <= PAIR_GAP[1]
                     and comp.narration[i] != comp.narration[j] and comp.noun_class[i] != comp.noun_class[j]]
            rng.shuffle(pairs)
            made = 0
            for i, j in pairs:
                if made >= PER_VIDEO_CLASS:
                    break
                stats["pairs"] += 1
                c0, c1 = max(0.0, comp.s[i] - CLIP_PAD), min(float(dur[vid]), comp.s[j] + CLIP_PAD)
                if np.any((real_c >= c0 - W) & (real_c <= c1 + W)):
                    stats["drop_real_sound_of_c"] += 1
                    continue
                clip = ga[(ga.s >= c0) & (ga.s <= c1)]
                if clip[clip.narration == comp.narration[i]].shape[0] > 1 or clip[clip.narration == comp.narration[j]].shape[0] > 1:
                    stats["drop_repeated_narration"] += 1
                    continue
                members = [place_onscreen(c, src, comp, ga, c0, c1) for src in (i, j)]
                if any(m is None for m in members):
                    stats["drop_not_identifiable"] += 1
                    continue
                ccomp = comp[(comp.s >= c0 - W) & (comp.s <= c1 + W)]
                for _ in range(60):
                    t = float(rng.uniform(c0 + 1, c1 - 1))
                    if len(ccomp) == 0 or pdens(c, t - ccomp.s.values).max() < NULL_FRAC * peak[c]:
                        _, eta0 = posterior(c, t, ga)
                        members.append(dict(label=NONE, t_insert=round(t, 3), lag=None, source_s=None,
                                            eta=round(float(eta0), 3), eta_null=round(float(eta0), 3), nearest_is_wrong=None))
                        break
                if len(members) < 3:
                    stats["drop_no_offscreen_slot"] += 1
                    continue
                cd = comp[(comp.s >= c0) & (comp.s <= c1) & ~comp.noun_class.isin([comp.noun_class[i], comp.noun_class[j]])]
                cd = cd[cd.narration.map(clip.narration.value_counts()) == 1]
                third = None
                for d in rng.permutation(np.array(cd.index)):
                    third = place_onscreen(c, d, comp, ga, c0, c1)
                    if third is not None:
                        break
                if third is not None:
                    members.append(third)
                    stats["k4"] += 1
                    dist = third["label"]
                else:
                    pool = clip[~clip.noun_class.isin([comp.noun_class[i], comp.noun_class[j]])].narration.unique()
                    if len(pool) == 0:
                        stats["drop_no_distractor"] += 1
                        continue
                    dist = str(rng.choice(pool))
                opts = [comp.narration[i], comp.narration[j], dist, NONE]
                perm = list(rng.permutation(3)) + [3]
                opts = [opts[k] for k in perm]
                asset = assets.iloc[int(rng.integers(len(assets)))]
                for m in members:
                    m["answer"] = "ABCD"[opts.index(m["label"])]
                    m["tau_ev"] = round(max(m["t_insert"], m["source_s"]) + 0.5, 3) if m["source_s"] is not None \
                        else round(min(m["t_insert"] + W, c1), 3)
                groups.append(dict(gid=f"f1_{args.split}_{len(groups):05d}", family="F1", split=args.split, video_id=vid,
                                   participant=part, sound_class=cname, clip=[round(c0, 3), round(c1, 3)],
                                   options=opts, members=members,
                                   asset=dict(video_id=asset.video_id, s=float(asset.s), e=float(asset.e),
                                              description=str(asset.description))))
                made += 1
                stats["groups"] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    st = dict(stats)
    st["classes_used"] = len(use)
    st["videos_with_groups"] = len({g["video_id"] for g in groups})
    on = [m for g in groups for m in g["members"] if m["source_s"] is not None]
    st["nearest_is_wrong_rate"] = round(float(np.mean([m["nearest_is_wrong"] for m in on])), 3) if on else None
    st["per_class"] = Counter(g["sound_class"] for g in groups).most_common()
    json.dump(st, open(args.out.with_suffix(".stats.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != "per_class"}), "\n", st["per_class"])


if __name__ == "__main__":
    main()
