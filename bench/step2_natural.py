"""Step 2, natural part of SAVR-Bench: questions on the original EPIC audio, nothing inserted (v3, 2026-12-10).

Real audio cannot be varied without losing its naturalness, so every natural item is a group with one member (K = 1);
the minimal-contrast group accuracy is defined on the controlled part only. Time labels come from the EPIC-Sounds
onsets and offsets, the EPIC-100 action intervals and, for source binding, the Bayes binding posterior of the
held-out coupling fit (engine.posterior). The constraints of the controlled families are kept where they apply:
  - the target sound is the only annotated event of its class in the clip, and the clip boundaries get the family
    minimum plus U(0, 120) s of padding (shortened, never below the minimum, to exclude other events of the class);
  - F1 options are actions compatible with the sound class, so the sound type alone does not single out the answer;
  - F3 and F8 use a sound class that is not compatible with the anchor action, so the sound is not that action's own;
  - target classes are discrete sounds a listener can single out (--classes: open/close, water, beep, click, pour,
    spray, zip); collisions and other recurring sounds are left out because the clip holds many similar ones.
Families:
  F1 source binding  "Which visible action produced <sound>?"  answer: the action with binding posterior >= 0.6
     (argmax, onset within [start - 0.5 s, end + 1 s], compatible); distractors: other compatible actions in the
     clip with posterior < 0.1 whose verb is at least half as associated with the sound class as the answer's verb
     (q(v|c)/q0(v) >= 0.5 of the answer's), nearest first, two of them; plus "none of the visible actions".
  F3 order  "When did <sound> occur relative to <A>?"  before (2 to 6 s before A starts), during (0.75 s inside A),
     after (2 to 6 s after A ends); labels are balanced while building; GPT judges that A could not itself make the
     sound (otherwise "during" follows from the question alone).
  F8 forward reminder  "When <sound> sounds, what is the person doing?"  an action under way at the onset (0.75 s
     inside it); the sound is compatible with none of the actions under way within 0.5 s of the onset, and none of the
     others is an option; options: 2 or 3 other actions within 35 s; no option verb is associated with the sound class
     (q(v|c)/q0(v) < 1.5), and GPT judges that none of the option actions could itself make the sound (cached in
     <out_dir>/../source_judge_cache.jsonl), so the question and options alone do not point to the answer.
Clip and query times: a natural item has one member, so its clip and its query times must not depend on the answer
(in a controlled group they are shared by members with different answers). Each item stores the span of a virtual
group, i.e. of all placements its options allow: F1 from the earliest option onset to the latest option onset plus
the 90th lag percentile; F3 from t - 6 - D to t + 6.5 + D for a sound at t and an anchor action of length D, which
covers A placed before, around and after the sound, and the clip is padded around this span, so the position of the
sound in the clip does not reveal the label; F8 over all option actions. Step 5 uses this span (virtual_first,
virtual_last) in place of the member's own events.
Off-screen sources (F4) are not built: H3 showed that the null probability of the fit is inflated, so off-screen
labels on real audio are unreliable. F2 is not built: a real action often produces several sound classes.
Writes <out_dir>/f{1,3,8}_groups_<pool>.jsonl (gids nf1_test_00000, ...) and .stats.json; members carry
`events` (the natural sound) and no `inserts`.
  python bench/step2_natural.py --pool test --out_dir bench/out/v3_full/natural/step2 --videos_list bench/out/v3_full/videos_eval.txt
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from engine import ETA_MIN, NONE, ROOT, Engine, phrase

PAD_EXTRA = 120.0
MINPAD = dict(F1=4.0, F3=4.0, F8=4.0)
EDGE = 2.0
MAX_DUR = 2.5
DISTINCT = "open / close,water,beep,click,pour,spray,zip"
PLAUS = 0.5
ASSOC = 1.5


def letters(options, m):
    m["answer"] = "ABCD"[options.index(m["label"])]
    return m


class Judge:
    """GPT (API endpoint, step3_paraphrase.chat) judges whether an action could itself make a sound; cached."""

    def __init__(self, path):
        self.path, self.cache = path, {}
        if path.exists():
            for l in open(path):
                r = json.loads(l)
                self.cache[(r["a"], r["c"])] = r["yes"]

    def prefetch(self, pairs, workers=8):
        import step3_paraphrase as P3
        from concurrent.futures import ThreadPoolExecutor
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]

        def ask(p):
            a, cls = p
            r = P3.chat(f'A first-person kitchen video shows a person doing "{a}". Could this action itself make '
                        f'{phrase(cls)}? Answer yes or no only.')
            return p, r.strip().lower().startswith("yes")

        if todo:
            with ThreadPoolExecutor(workers) as ex, open(self.path, "a") as f:
                for p, y in ex.map(ask, todo):
                    self.cache[p] = y
                    f.write(json.dumps(dict(a=p[0], c=p[1], yes=y)) + "\n")

    def could_make(self, actions, cls):
        self.prefetch([(a, cls) for a in actions], workers=4)
        return {a: self.cache[(a, cls)] for a in actions}


class Nat:
    def __init__(self, E, heldout, judge=None):
        self.E, self.heldout, self.judge = E, set(heldout), judge
        S = E.S
        self.S = S[S.cid.isin(E.use)]

    def window(self, vid, fam, first, last, x):
        """Clip around [first, last] with random padding, shortened (never below the family minimum) so that x is the
        only event of its class in the clip. Redrawing the padding instead gave the same position-probe accuracy on
        F3 (0.60 vs 0.605) with 30% fewer items."""
        E = self.E
        c0 = max(0.0, first - MINPAD[fam] - float(E.rng.uniform(0, PAD_EXTRA)))
        c1 = min(float(E.dur[vid]), last + MINPAD[fam] + float(E.rng.uniform(0, PAD_EXTRA)))
        same = self.S[(self.S.video_id == vid) & (self.S.cid == x.cid) & (self.S.index != x.name)]
        for _, o in same.iterrows():
            if o.e > c0 - EDGE and o.s < c1 + EDGE:
                if o.s < x.s:
                    c0 = max(c0, o.e + EDGE)
                else:
                    c1 = min(c1, o.s - EDGE)
        if c0 > first - MINPAD[fam] or c1 < last + MINPAD[fam]:
            return None
        return round(c0, 3), round(c1, 3)

    @staticmethod
    def clip_over(ga, c0, c1):
        """Actions visible in the clip, including one already under way at its start (Engine.clip_of counts onsets
        only), so that an option or anchor named once in the clip has no second, earlier instance on screen."""
        return ga[(ga.e > c0) & (ga.s < c1)]

    def group(self, fam, vid, clip, question, options, member, x, **extra):
        name = self.E.classes[x.cid]
        return dict(family=fam, split=self.E.split, video_id=vid, participant=vid.split("_")[0], clip=list(clip),
                    question=question, options=options, assets=[], members=[member], natural=True,
                    sound_class=name, class_heldout=name in self.heldout, **extra)

    @staticmethod
    def event(x, E):
        return [dict(t=round(float(x.s), 3), e=round(float(x.e), 3), cls=E.classes[x.cid])]

    def f1(self, x, ga, vid, st):
        E = self.E
        c, t = int(x.cid), float(x.s)
        eta, _ = E.posterior(c, t, ga)
        if not eta:
            return None
        src = max(eta, key=eta.get)
        S_ = ga.loc[src]
        if eta[src] < ETA_MIN or not (S_.s - 0.5 <= t <= S_.e + 1.0) or not E.compat_one(c, S_):
            st["f1_not_identifiable"] += 1
            return None
        win = self.window(vid, "F1", min(S_.s, t), max(S_.e, x.e), x)
        if win is None:
            st["f1_no_clean_window"] += 1
            return None
        clip = self.clip_over(ga, *win)
        if not E.unique(clip, S_.narration):
            return None
        comp = clip[E.compat(c, clip) & (clip.noun_class != S_.noun_class) & (clip.narration != S_.narration)
                    & (E.ratio[c, clip.vid_.values] >= PLAUS * E.ratio[c, S_.vid_])]
        comp = comp.loc[np.array([E.unique(clip, n) and eta.get(i, 0.0) < 0.1 for i, n in zip(comp.index, comp.narration)], bool)]
        if len(comp) == 0:
            st["f1_no_compatible_distractor"] += 1
            return None
        comp = comp.assign(dist=(comp.s - t).abs()).sort_values("dist")
        dist = list(dict.fromkeys(comp.narration))[:2]
        if len(dist) < 2:
            st["f1_one_plausible_distractor"] += 1
            return None
        opts = [S_.narration] + dist
        orows = [clip[clip.narration == n].iloc[0] for n in opts]
        up = max(E.lag_q(c, 0.9), 0.0)
        vlast = max(max(r.s + up for r in orows), t) + 0.5
        opts = [opts[k] for k in E.rng.permutation(3)] + [NONE]
        m = dict(label=S_.narration, inserts=[], events=self.event(x, E), tau_ev=round(max(t, S_.s) + 0.5, 3),
                 lag=round(t - S_.s, 3), eta=round(float(eta[src]), 3), n_amb=E.n_amb(t, ga), onscreen=True,
                 nearest_is_wrong=bool((ga.s - t).abs().idxmin() != src))
        return self.group("F1", vid, win, f"Which visible action produced {phrase(E.classes[c])}?", opts, letters(opts, m), x,
                          source_action=S_.narration, virtual_first=round(min(min(r.s for r in orows), t), 3),
                          virtual_last=round(min(vlast, win[1]), 3))

    F3_WINS = ("before it started", "while it was under way", "after it ended")

    def f3_hits(self, x, ga):
        E = self.E
        c, t, d = int(x.cid), float(x.s), float(x.e - x.s)
        near = ga[(ga.e - ga.s >= 2.0) & (ga.s <= t + 6) & (ga.e >= t - 6)]
        hits = []
        for i, A in near.iterrows():
            if E.compat_one(c, A):
                continue
            ok = (A.s - 6 <= t <= A.s - 2 - d, A.s + 0.75 <= t <= A.e - 0.75 - d, A.e + 2 <= t <= A.e + 6)
            hits += [(lab, i) for lab, o in zip(self.F3_WINS, ok) if o]
        return hits

    def f3(self, x, ga, vid, st, want):
        E = self.E
        c, t = int(x.cid), float(x.s)
        hits = self.f3_hits(x, ga)
        if not hits:
            return None
        if self.judge is not None:
            yes = self.judge.could_make([ga.loc[i].narration for _, i in hits], E.classes[c])
            hits = [h for h in hits if not yes[ga.loc[h[1]].narration]]
            if not hits:
                st["f3_anchor_could_make_sound"] += 1
                return None
        hits.sort(key=lambda h: (want[h[0]], E.rng.random()))
        for lab, i in hits:
            A = ga.loc[i]
            D = float(A.e - A.s)
            win = self.window(vid, "F3", t - 6 - D, t + 6 + D, x)
            if win is None:
                st["f3_no_clean_window"] += 1
                continue
            clip = self.clip_over(ga, *win)
            if not E.unique(clip, A.narration):
                continue
            opts = [self.F3_WINS[k] for k in E.rng.permutation(3)]
            m = dict(label=lab, inserts=[], events=self.event(x, E), tau_ev=round(max(t, A.s) + 0.5, 3),
                     gap=round(t - A.s, 3), n_amb=E.n_amb(t, ga), onscreen=False)
            return self.group("F3", vid, win, f'When did {phrase(E.classes[c])} occur relative to "{A.narration}"?', opts,
                              letters(opts, m), x, action=A.narration, action_s=round(A.s, 3), action_e=round(A.e, 3),
                              virtual_first=round(t - 6 - D, 3), virtual_last=round(t + 6.5 + D, 3))
        return None

    def f8(self, x, ga, vid, st):
        E = self.E
        c, t = int(x.cid), float(x.s)
        under = ga[(ga.s + 0.75 <= t) & (ga.e - 0.75 >= t) & (ga.e - ga.s >= 2.0)]
        near = ga[(ga.s <= t + 0.5) & (ga.e >= t - 0.5)]
        if len(under) == 0:
            st["f8_no_action"] += 1
            return None
        if any(E.compat_one(c, r) or E.ratio[c, r.vid_] >= ASSOC for _, r in near.iterrows()):
            st["f8_sound_of_action"] += 1
            return None
        xi = under.index[int(E.rng.integers(len(under)))]
        X = ga.loc[xi]
        others = ga[~ga.index.isin(near.index) & ((ga.s - t).abs() <= 35)]
        near_keys = {(r.verb_class, r.noun_class) for _, r in near.iterrows()}
        picked, keys = [], set(near_keys)
        for j in E.rng.permutation(np.array(others.index)):
            Y = ga.loc[j]
            key = (Y.verb_class, Y.noun_class)
            if E.ratio[c, Y.vid_] >= ASSOC:
                continue
            if key in keys or any(Y.narration in n or n in Y.narration for n in list(near.narration) + [ga.loc[p].narration for p in picked]):
                continue
            picked.append(j)
            keys.add(key)
            if len(picked) == 3:
                break
        if len(picked) < 2:
            st["f8_too_few_options"] += 1
            return None
        rows = ga.loc[[xi] + picked]
        win = self.window(vid, "F8", min(rows.s.min(), t), max(rows.e.max(), x.e), x)
        if win is None:
            st["f8_no_clean_window"] += 1
            return None
        clip = self.clip_over(ga, *win)
        names = [n for n in rows.narration if E.unique(clip, n)]
        if X.narration not in names or len(names) < 3:
            return None
        if self.judge is not None and any(self.judge.could_make(names, E.classes[c]).values()):
            st["f8_option_could_make_sound"] += 1
            return None
        opts = [names[k] for k in E.rng.permutation(len(names))]
        m = dict(label=X.narration, inserts=[], events=self.event(x, E), tau_ev=round(t + 0.5, 3), n_amb=E.n_amb(t, ga),
                 onscreen=False)
        orows = rows[rows.narration.isin(names)]
        vfirst, vlast = float(orows.s.min()) + 0.75, max(float(orows.e.max()) - 0.25, t + 0.5)
        if vlast - vfirst > 55:
            st["f8_options_too_far_apart"] += 1
            return None
        return self.group("F8", vid, win, f"When {phrase(E.classes[c])} sounds, what is the person doing?", opts,
                          letters(opts, m), x, action=X.narration, action_s=round(X.s, 3), action_e=round(X.e, 3),
                          virtual_first=round(max(vfirst, win[0]), 3), virtual_last=round(min(vlast, win[1]), 3))


def main():
    global PAD_EXTRA
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["dev", "test"], default="test")
    ap.add_argument("--families", default="F1,F3,F8")
    ap.add_argument("--cap", type=int, default=6, help="items per video and family")
    ap.add_argument("--classes", default=DISTINCT,
                    help="target sound classes: discrete sounds a listener can single out in a kitchen clip; collisions, "
                         "scrubbing, rustling, sliding, stirring and chopping recur every few seconds")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--pad_extra", type=float, default=PAD_EXTRA)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--videos_list", type=Path, default=None)
    ap.add_argument("--no_judge", action="store_true", help="skip the GPT source check of F8 options")
    args = ap.parse_args()
    PAD_EXTRA = args.pad_extra
    part = json.load(open(ROOT / "bench/out/partition.json"))
    E = Engine(args.pool, args.seed, pool=set(part["pools"][args.pool]), fit_path=ROOT / part["fit"])
    if args.videos_list:
        E.restrict({l.split()[0] for l in open(args.videos_list) if l.strip()})
    vids = set(E.A.video_id)
    N = Nat(E, part["heldout_classes"], None if args.no_judge else Judge(args.out_dir.parent / "source_judge_cache.jsonl"))
    N.S = N.S[N.S.video_id.isin(vids)]
    targets = set(args.classes.split(","))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fam in args.families.split(","):
        st, items, want = Counter(), [], Counter({k: 0 for k in ("before it started", "while it was under way", "after it ended")})
        for vid, ga in E.A.groupby("video_id"):
            sv = N.S[(N.S.video_id == vid) & (N.S.e - N.S.s >= 0.3) & (N.S.e - N.S.s <= MAX_DUR) & N.S["class"].isin(targets)]
            if fam == "F1":
                sv = sv[sv["class"] != "footstep"]
            if fam == "F3" and N.judge is not None:
                N.judge.prefetch([(ga.loc[j].narration, E.classes[int(sv.loc[i].cid)])
                                  for i in sv.index for _, j in N.f3_hits(sv.loc[i], ga)])
            made, used = 0, []
            for i in E.rng.permutation(np.array(sv.index)):
                if made >= args.cap:
                    break
                x = sv.loc[i]
                if any(abs(x.s - u) < 15 for u in used):
                    continue
                st["sounds_tried"] += 1
                g = N.f1(x, ga, vid, st) if fam == "F1" else N.f3(x, ga, vid, st, want) if fam == "F3" else N.f8(x, ga, vid, st)
                if g is None:
                    continue
                g["gid"] = f"n{fam.lower()}_{args.pool}_{len(items):05d}"
                items.append(g)
                used.append(float(x.s))
                made += 1
                if fam == "F3":
                    want[g["members"][0]["label"]] += 1
        out = args.out_dir / f"{fam.lower()}_groups_{args.pool}.jsonl"
        with open(out, "w") as f:
            for g in items:
                f.write(json.dumps(g) + "\n")
        st = dict(st, anchors=st["sounds_tried"], groups=len(items), videos=len({g["video_id"] for g in items}),
                  K={"1": len(items)}, answers=Counter(g["members"][0]["label"] if fam == "F3" else g["members"][0]["answer"] for g in items),
                  classes=Counter(g["sound_class"] for g in items).most_common(10),
                  heldout_class=sum(g["class_heldout"] for g in items))
        json.dump(st, open(out.with_suffix(".stats.json"), "w"), indent=1, default=str)
        print(fam, json.dumps(st, default=str), flush=True)


if __name__ == "__main__":
    main()
