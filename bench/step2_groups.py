"""Step 2 of the SAVR-Bench pipeline, families F1 to F4 and F6 to F8 (metadata only; F5 is not built by
insertion, see bench/README.md). Uses bench/engine.py. F1 here is v2; bench/step2_groups_f1.py keeps v1.

Clip windows: the anchor actions are padded on each side by a family minimum plus U(0, 120) s, independently, so
that clips last about one to five minutes and the position of an insertion within the clip carries almost no
information about the answer (checked by bench/audit_position.py; centred 20 s clips gave a position-only probe
accuracy of 0.96 to 0.99).

F1 sound -> vision: "Which visible action produced <sound>?" As v1 (two compatible actions with different nouns 1.5
   to 8 s apart, members after A, after B, after a third compatible action D when identifiable, or at a null slot),
   now with the action-interval constraint, the stricter null slot and long random windows.

F2 vision -> sound: "Which sound came from <A>?" Two or three sound classes compatible with A (different coarse
   types, at most one collision class); member k places class k after A with an identifiable lag and the others at
   null slots; a last member places all of them at null slots (answer "none of these sounds").
F3 order: "When did <sound> occur relative to <A>?" An independent sound (not compatible with A, null slot) placed
   2 to 6 s before A starts, while A is under way, or 2 to 6 s after A ends.
F4 source visibility: "Is the source of <sound> visible?" Placed after a compatible A with an identifiable lag
   (yes) or at a null slot (no). Two members.
F6 interval counting: "How many times did <sound> occur while the person was doing <A>?" Every member has the same
   train of three insertions of one independent sound with the same gaps; the train is shifted so that n of them
   (0 to 3) fall inside A and the rest outside it, so the audio alone carries the same pattern in every member.
F7 consistency: "Is <sound> in sync with <A>?" A sound compatible with A placed at a typical lag (interquartile
   range of p_hat), more than 1 s before A starts and below 5% of the peak density, or more than 1 s after A ends
   and beyond the 98th lag percentile. Only classes whose 10th to 90th lag percentiles span at most 2.8 s.
F8 forward reminder: "When <sound> sounds, what is he doing?" An independent sound placed inside one of three or
   four actions that do not overlap any other annotated action at that time.
All members of a group carry the same assets; only insertion times differ."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from engine import GAP, NONE, ROOT, Engine, coarse, phrase

INDEP = ["beep", "click", "open / close"]
COUNT = ["beep", "click"]
NONE_SOUND = "none of these sounds"


def nouns(act):
    return set(json.loads(act.all_noun_classes))


def letters(options, members):
    for m in members:
        m["answer"] = "ABCD"[options.index(m["label"])]
    return members


PAD_EXTRA = 120.0
MINPAD = dict(F1=4.0, F2=4.0, F3=7.0, F4=4.0, F6=20.0, F7=5.0, F8=4.0)


def window(E, ga, A, vid, fam, first=None, last=None):
    """Clip around the anchor with independent random padding on both sides, so that the position of the anchor
    (and of every insertion) within the clip carries no information about the answer."""
    s0 = A.s if first is None else first
    e1 = A.e if last is None else last
    c0 = max(0.0, s0 - MINPAD[fam] - float(E.rng.uniform(0, PAD_EXTRA)))
    c1 = min(float(E.dur[vid]), e1 + MINPAD[fam] + float(E.rng.uniform(0, PAD_EXTRA)))
    return c0, c1, E.clip_of(ga, c0, c1)


def place_after(E, c, i, A, ga, c0, c1, d, lo=None, hi=None):
    for _ in range(30):
        lag = E.sample_lag(c, lo, hi) if lo is not None else E.sample_lag(c)
        if lag is None:
            return None
        t = A.s + lag
        if c0 + 1 <= t <= c1 - 1 - d and A.s - 0.5 <= t <= A.e + 1.0:
            ok, eta = E.identifiable(c, i, t, ga)
            if ok:
                return dict(t=round(t, 3), lag=round(lag, 3), eta=eta)
    return None


P_HARD = 0.7


def place_hard(E, c, src, S_, ga, c0, c1, d):
    """Identifiable placements after the source; with probability P_HARD take one whose nearest action is not the source."""
    ok = []
    for _ in range(30):
        lag = E.sample_lag(c)
        t = S_.s + lag
        if not (c0 + 1 <= t <= c1 - 1 - d and S_.s - 0.5 <= t <= S_.e + 1.0):
            continue
        good, eta = E.identifiable(c, src, t, ga)
        if good:
            ok.append(dict(label=S_.narration, inserts=[dict(a=0, t=round(t, 3))], tau_ev=round(max(t, S_.s) + 0.5, 3),
                           lag=round(lag, 3), eta=eta, n_amb=E.n_amb(t, ga), onscreen=True,
                           nearest_is_wrong=bool((ga.s - t).abs().idxmin() != src)))
    if not ok:
        return None
    hard = [m for m in ok if m["nearest_is_wrong"]]
    pool = hard if hard and E.rng.random() < P_HARD else ok
    return pool[int(E.rng.integers(len(pool)))]


def f1(E, i, A, ga, vid, st):
    for c in E.rng.permutation(E.use):
        if not E.compat_one(c, A):
            continue
        comp = ga[E.compat(c, ga)]
        part = comp[(comp.s - A.s >= 1.5) & (comp.s - A.s <= 8.0) & (comp.noun_class != A.noun_class)
                    & (comp.narration != A.narration)]
        if len(part) == 0:
            continue
        j = part.index[int(E.rng.integers(len(part)))]
        B = ga.loc[j]
        c0, c1, clip = window(E, ga, A, vid, "F1", last=B.e)
        if not (E.unique(clip, A.narration) and E.unique(clip, B.narration)) or not E.real_clear([c], vid, c0, c1):
            st["f1_clip_rejected"] += 1
            continue
        ast = E.asset(c, vid[:3])
        if ast is None:
            continue
        d = ast["e"] - ast["s"]
        members = [place_hard(E, c, i, A, ga, c0, c1, d), place_hard(E, c, j, B, ga, c0, c1, d)]
        if any(m is None for m in members):
            st["f1_not_identifiable"] += 1
            continue
        sl = E.slots(c, ga, c0 + 1, c1 - 1 - d, 1, 3.0, avoid=[A.s, B.s])
        if sl is None:
            st["f1_no_null_slot"] += 1
            continue
        members.append(dict(label=NONE, inserts=[dict(a=0, t=sl[0])], tau_ev=E.tau_off(c, sl[0], c1), lag=None, eta=None,
                            n_amb=E.n_amb(sl[0], ga), onscreen=False, nearest_is_wrong=None))
        cd = comp[(comp.s >= c0) & (comp.s <= c1) & ~comp.noun_class.isin([A.noun_class, B.noun_class])]
        third = None
        for k in E.rng.permutation(np.array(cd.index)):
            if E.unique(clip, ga.loc[k].narration):
                third = place_hard(E, c, k, ga.loc[k], ga, c0, c1, d)
                if third is not None:
                    break
        if third is not None:
            members.append(third)
            dist = third["label"]
        else:
            pool = clip[~clip.noun_class.isin([A.noun_class, B.noun_class])].narration.unique()
            if len(pool) == 0:
                st["f1_no_distractor"] += 1
                continue
            dist = str(E.rng.choice(pool))
        opts = [A.narration, B.narration, dist]
        opts = [opts[k] for k in E.rng.permutation(3)] + [NONE]
        name = E.classes[c]
        return E.group("F1", vid, c0, c1, f"Which visible action produced {phrase(name)}?", opts, [ast],
                       letters(opts, members), sound_class=name)
    return None


def f2(E, i, A, ga, vid, st):
    c0, c1, clip = window(E, ga, A, vid, "F2")
    if not E.unique(clip, A.narration):
        return None
    chosen, keys, tgt, assets = [], set(), {}, []
    for c in E.rng.permutation(E.use):
        name = E.classes[c]
        if not E.compat_one(c, A) or coarse(name) in keys or not E.real_clear([c], vid, c0, c1):
            continue
        ast = E.asset(c, vid[:3])
        if ast is None:
            continue
        p = place_after(E, c, i, A, ga, c0, c1, ast["e"] - ast["s"])
        if p is None:
            continue
        chosen.append(int(c))
        keys.add(coarse(name))
        tgt[c] = p
        assets.append(ast)
        if len(chosen) == 3:
            break
    if len(chosen) < 2:
        st["f2_too_few_classes"] += 1
        return None
    null = {}
    for c in chosen:
        sl = E.slots(c, ga, c0 + 1, c1 - 3.5, 1, 3.0, avoid=[tgt[x]["t"] for x in chosen] + list(null.values()))
        if sl is None:
            st["f2_no_null_slot"] += 1
            return None
        null[c] = sl[0]
    members = []
    for k, c in enumerate(chosen):
        ins = [dict(a=j, t=tgt[x]["t"] if j == k else null[x]) for j, x in enumerate(chosen)]
        members.append(dict(label=phrase(E.classes[c]), inserts=ins, tau_ev=round(max(tgt[c]["t"], A.s) + 0.5, 3),
                            lag=tgt[c]["lag"], eta=tgt[c]["eta"], n_amb=E.n_amb(tgt[c]["t"], ga), onscreen=True))
    members.append(dict(label=NONE_SOUND, inserts=[dict(a=j, t=null[x]) for j, x in enumerate(chosen)],
                        tau_ev=round(min(c1, A.s + max(E.lag_q(x, 0.95) for x in chosen) + 0.5), 3),
                        lag=None, eta=None, n_amb=None, onscreen=False))
    opts = [phrase(E.classes[c]) for c in chosen]
    opts = [opts[k] for k in E.rng.permutation(len(opts))] + [NONE_SOUND]
    return E.group("F2", vid, c0, c1, f'Which sound came from the action "{A.narration}"?', opts, assets,
                   letters(opts, members), action=A.narration, action_s=round(A.s, 3), action_e=round(A.e, 3))


def f3(E, i, A, ga, vid, st):
    if A.e - A.s < 2.0:
        return None
    c0, c1, clip = window(E, ga, A, vid, "F3")
    if not E.unique(clip, A.narration):
        return None
    for name in E.rng.permutation([x for x in INDEP if E.cid(x) in E.use]):
        c = E.cid(name)
        if E.compat_one(c, A) or not E.real_clear([c], vid, c0, c1):
            continue
        ast = E.asset(c, vid[:3], max_dur=1.5)
        if ast is None:
            continue
        d = ast["e"] - ast["s"]
        wins = {"before it started": (A.s - 6, A.s - 2 - d), "while it was under way": (A.s + 0.75, A.e - 0.75),
                "after it ended": (A.e + 2, A.e + 6)}
        members = []
        for lab, (lo, hi) in wins.items():
            sl = E.slots(c, ga, max(lo, c0 + 0.5), min(hi, c1 - 0.5 - d), 1, 0.0)
            if sl is None:
                break
            t = sl[0]
            members.append(dict(label=lab, inserts=[dict(a=0, t=t)], tau_ev=round(max(t, A.s) + 0.5, 3),
                                gap=round(t - A.s, 3), n_amb=E.n_amb(t, ga), onscreen=False))
        if len(members) < 3:
            st["f3_no_slot"] += 1
            continue
        opts = [list(wins)[k] for k in E.rng.permutation(3)]
        return E.group("F3", vid, c0, c1, f'When did {phrase(name)} occur relative to "{A.narration}"?', opts, [ast],
                       letters(opts, members), action=A.narration, action_s=round(A.s, 3), action_e=round(A.e, 3))
    return None


def f4(E, i, A, ga, vid, st):
    c0, c1, clip = window(E, ga, A, vid, "F4")
    if not E.unique(clip, A.narration):
        return None
    for c in E.rng.permutation(E.use):
        if not E.compat_one(c, A) or not E.real_clear([c], vid, c0, c1):
            continue
        ast = E.asset(c, vid[:3])
        if ast is None:
            continue
        d = ast["e"] - ast["s"]
        p = place_after(E, c, i, A, ga, c0, c1, d)
        sl = E.slots(c, ga, c0 + 1, c1 - 1 - d, 1, 3.0, avoid=[A.s]) if p else None
        if sl is None:
            st["f4_no_placement"] += 1
            continue
        name = E.classes[c]
        members = [dict(label="yes", inserts=[dict(a=0, t=p["t"])], tau_ev=round(max(p["t"], A.s) + 0.5, 3),
                        lag=p["lag"], eta=p["eta"], n_amb=E.n_amb(p["t"], ga), onscreen=True),
                   dict(label="no", inserts=[dict(a=0, t=sl[0])], tau_ev=E.tau_off(c, sl[0], c1),
                        lag=None, eta=None, n_amb=E.n_amb(sl[0], ga), onscreen=False)]
        opts = ["yes", "no"]
        return E.group("F4", vid, c0, c1, f"Is the source of {phrase(name)} visible in the video?", opts, [ast],
                       letters(opts, members), source_action=A.narration)
    return None


def f6(E, i, A, ga, vid, st):
    if A.e - A.s < 8.0:
        return None
    c0, c1, clip = window(E, ga, A, vid, "F6")
    if not E.unique(clip, A.narration):
        return None
    for name in E.rng.permutation([x for x in COUNT if E.cid(x) in E.use]):
        c = E.cid(name)
        if E.compat_one(c, A) or not E.real_clear([c], vid, c0, c1):
            continue
        ast = E.asset(c, vid[:3], max_dur=1.2)
        if ast is None:
            continue
        d = ast["e"] - ast["s"]
        off = np.cumsum([0.0] + list(E.rng.uniform(d + 2.5, d + 4.0, 2)))
        if A.e - A.s < off[-1] + 1.5 + d:
            st["f6_action_too_short"] += 1
            continue
        found = {}
        for _ in range(600):
            x = float(E.rng.uniform(A.s - off[-1] - 10, A.e + 10))
            ts = x + off
            ins = (ts >= A.s + 0.75) & (ts <= A.e - 0.75 - d)
            out = (ts <= A.s - 1.5 - d) | (ts >= A.e + 1.5)
            if not np.all(ins | out) or ts[0] < c0 + 0.5 or ts[-1] > c1 - 0.5 - d:
                continue
            n = int(ins.sum())
            if n not in found and all(E.null_ok(c, t, ga) for t in ts):
                found[n] = [round(float(t), 3) for t in ts]
            if len(found) == 4:
                break
        if len(found) < 4:
            st["f6_no_train_position"] += 1
            continue
        members = [dict(label=str(n), inserts=[dict(a=0, t=t) for t in found[n]], tau_ev=round(A.e + 0.5, 3),
                        onscreen=False) for n in range(4)]
        opts = ["0", "1", "2", "3"]
        return E.group("F6", vid, c0, c1, f'How many times did {phrase(name)} occur while the person was doing "{A.narration}"?',
                       opts, [ast], letters(opts, members), action=A.narration, action_s=round(A.s, 3), action_e=round(A.e, 3),
                       train_offsets=[round(float(o), 3) for o in off])
    return None


def f7(E, i, A, ga, vid, st):
    c0, c1, clip = window(E, ga, A, vid, "F7")
    if not E.unique(clip, A.narration):
        return None
    for c in E.rng.permutation(E.use):
        if not E.compat_one(c, A) or E.lag_q(c, 0.9) - E.lag_q(c, 0.1) > 2.8 or not E.real_clear([c], vid, c0, c1):
            continue
        ast = E.asset(c, vid[:3])
        if ast is None:
            continue
        d = ast["e"] - ast["s"]
        p = place_after(E, c, i, A, ga, c0, c1, d, E.lag_q(c, 0.25), E.lag_q(c, 0.75))
        if p is None:
            continue
        q02, q98 = E.lag_q(c, 0.02), E.lag_q(c, 0.98)
        thr = 0.05 * E.peak[c]
        out = {}
        for lab, lo, hi in (("the sound comes too early", A.s + q02 - 2.5, min(A.s + q02 - 1.0, A.s - 1.0)),
                            ("the sound comes too late", max(A.s + q98 + 1.0, A.e + 1.0), max(A.s + q98 + 1.0, A.e + 1.0) + 1.5)):
            for _ in range(40):
                if hi <= lo:
                    break
                t = float(E.rng.uniform(lo, hi))
                if c0 + 0.5 <= t <= c1 - 0.5 - d and E.pdens(c, t - A.s)[0] < thr and E.null_ok(c, t, ga, exclude=[i]):
                    out[lab] = round(t, 3)
                    break
        if len(out) < 2:
            st["f7_no_shift"] += 1
            continue
        members = [dict(label="in sync", inserts=[dict(a=0, t=p["t"])], tau_ev=round(max(p["t"], A.s) + 0.5, 3),
                        lag=p["lag"], eta=p["eta"], n_amb=E.n_amb(p["t"], ga), onscreen=True)]
        for lab, t in out.items():
            members.append(dict(label=lab, inserts=[dict(a=0, t=t)], tau_ev=round(max(t, A.s) + 0.5, 3),
                                lag=round(t - A.s, 3), eta=None, n_amb=E.n_amb(t, ga), onscreen=True))
        opts = [m["label"] for m in members]
        opts = [opts[k] for k in E.rng.permutation(3)]
        name = E.classes[c]
        return E.group("F7", vid, c0, c1, f'Is {phrase(name)} in sync with "{A.narration}"?', opts, [ast],
                       letters(opts, members), action=A.narration, action_s=round(A.s, 3), action_e=round(A.e, 3))
    return None


def f8(E, i, A, ga, vid, st):
    if A.e - A.s < 2.0:
        return None
    cand = ga[(ga.s >= A.s) & (ga.s <= A.s + 35) & (ga.e - ga.s >= 2.0)]
    picked, keys = [], set()
    for j in [i] + [x for x in E.rng.permutation(np.array(cand.index)) if x != i]:
        X = ga.loc[j]
        key = (X.verb_class, X.noun_class)
        if key in keys or any(X.narration in ga.loc[p].narration or ga.loc[p].narration in X.narration for p in picked):
            continue
        picked.append(j)
        keys.add(key)
        if len(picked) == 4:
            break
    if len(picked) < 3:
        return None
    c0, c1, clip = window(E, ga, A, vid, "F8", first=min(ga.loc[picked].s), last=max(ga.loc[picked].e))
    picked = [j for j in picked if E.unique(clip, ga.loc[j].narration)]
    if len(picked) < 3:
        return None
    for name in E.rng.permutation([x for x in INDEP if E.cid(x) in E.use]):
        c = E.cid(name)
        if any(E.compat_one(c, ga.loc[j]) for j in picked) or not E.real_clear([c], vid, c0, c1):
            continue
        ast = E.asset(c, vid[:3], max_dur=1.5)
        if ast is None:
            continue
        members = []
        for j in picked:
            X = ga.loc[j]
            for _ in range(30):
                t = float(E.rng.uniform(X.s + 0.75, X.e - 0.75))
                other = ga[(ga.index != j) & (ga.s <= t + 0.5) & (ga.e >= t - 0.5)]
                if len(other) == 0 and E.null_ok(c, t, ga):
                    members.append(dict(label=X.narration, inserts=[dict(a=0, t=round(t, 3))], tau_ev=round(t + 0.5, 3),
                                        n_amb=E.n_amb(t, ga), onscreen=False))
                    break
        if len(members) < 3:
            st["f8_no_clean_slot"] += 1
            continue
        opts = [m["label"] for m in members]
        if len(opts) == 3:
            used = set().union(*(nouns(ga.loc[j]) for j in picked))
            pool = clip[[not (nouns(r) & used) for _, r in clip.iterrows()]].narration.unique()
            if len(pool):
                opts.append(str(E.rng.choice(pool)))
        opts = [opts[k] for k in E.rng.permutation(len(opts))]
        return E.group("F8", vid, c0, c1, f"When {phrase(name)} sounds, what is the person doing?", opts, [ast],
                       letters(opts, members))
    return None


FAMILIES = dict(F1=f1, F2=f2, F3=f3, F4=f4, F6=f6, F7=f7, F8=f8)


def main():
    global PAD_EXTRA
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--pool", choices=["train", "dev", "test"], default=None,
                    help="use the pool of bench/out/partition.json instead of an EPIC split (step 6, v3)")
    ap.add_argument("--exclude_classes", default="", help="comma-separated sound classes never inserted")
    ap.add_argument("--families", default="F1,F2,F3,F4,F6,F7,F8")
    ap.add_argument("--cap", type=int, default=4, help="groups per video and family")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pad_extra", type=float, default=PAD_EXTRA)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "bench/out/v2")
    ap.add_argument("--videos_from", type=Path, nargs="*", default=None,
                    help="restrict anchors and assets to videos with a file <video_id>.* in these folders")
    ap.add_argument("--videos_list", type=Path, default=None,
                    help="restrict to the video ids in this file (one per line), e.g. the videos available on the compute node")
    args = ap.parse_args()
    PAD_EXTRA = args.pad_extra
    if args.pool:
        part = json.load(open(ROOT / "bench/out/partition.json"))
        E = Engine(args.pool, args.seed, pool=set(part["pools"][args.pool]), fit_path=ROOT / part["fit"])
        args.split = args.pool
    else:
        E = Engine(args.split, args.seed)
    if args.exclude_classes:
        E.use = [c for c in E.use if E.classes[c] not in args.exclude_classes.split(",")]
    if args.videos_from:
        E.restrict({p.stem for d in args.videos_from for p in d.glob("P*_*.*")})
    if args.videos_list:
        E.restrict({l.split()[0] for l in open(args.videos_list) if l.strip()})
    for fam in args.families.split(","):
        st, groups = Counter(), []
        for vid, ga in E.A.groupby("video_id"):
            made, used = 0, set()
            for i in E.rng.permutation(np.array(ga.index)):
                if made >= args.cap:
                    break
                A = ga.loc[i]
                if any(abs(A.s - u) < 15 for u in used):
                    continue
                st["anchors"] += 1
                g = FAMILIES[fam](E, i, A, ga, vid, st)
                if g is None:
                    continue
                g["gid"] = f"{fam.lower()}_{args.split}_{len(groups):05d}"
                groups.append(g)
                used.add(A.s)
                made += 1
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out = args.out_dir / f"{fam.lower()}_groups_{args.split}.jsonl"
        with open(out, "w") as f:
            for g in groups:
                f.write(json.dumps(g) + "\n")
        st = dict(st, groups=len(groups), videos=len({g["video_id"] for g in groups}),
                  K=dict(Counter(len(g["members"]) for g in groups)),
                  classes=Counter(a["cls"] for g in groups for a in g["assets"]).most_common(8))
        json.dump(st, open(out.with_suffix(".stats.json"), "w"), indent=1, default=str)
        print(fam, json.dumps(st, default=str), flush=True)


if __name__ == "__main__":
    main()
