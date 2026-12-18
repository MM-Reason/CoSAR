"""Natural (non-CIGT) training data, represented as one-member groups without insertions so that the same stream
builder and training loop apply.

  load_natural_jsonl   any audio-visual instruction set converted to rows {gid?, video_id, clip [t0, t1], question,
                       options, answer (letter), tau_q?, tau_ev?, audio_necessary?}; extra fields are ignored
  epic_visual_groups   visual-only questions from EPIC-KITCHENS-100 narrations ("What is the person doing now?",
                       answered at the action), answerable without audio: the audio-unnecessary share of the rho sweep
                       (RQ2) and the in-domain part of the natural mixture"""
import json
from pathlib import Path

import numpy as np

from ..paths import RAW
from .groups import Group, Member

LETTERS = "ABCDEFGH"


def _group(gid, family, vid, clip, question, options, answer, tau_q, tau_ev, audio_necessary):
    m = Member(k=0, label=options[LETTERS.index(answer)], answer=answer, inserts=[], tau_ev=float(tau_ev),
               query_times=dict(realtime=float(tau_q)))
    return Group(gid=gid, family=family, split="natural", video_id=vid, clip=tuple(clip), question=question,
                 options=list(options), assets=[], members=[m], query_times=dict(realtime=float(tau_q)),
                 query_times_source="natural", extra=dict(audio_necessary=bool(audio_necessary)))


def load_natural_jsonl(path, family="NAT"):
    out = []
    for i, line in enumerate(open(path)):
        if not line.strip():
            continue
        d = json.loads(line)
        clip = d.get("clip") or [d.get("t0", 0.0), d.get("t1")]
        tq = d.get("tau_q", clip[1])
        out.append(_group(d.get("gid", f"nat_{i:06d}"), d.get("family", family), d["video_id"], clip, d["question"],
                          d["options"], d["answer"], tq, d.get("tau_ev", tq), d.get("audio_necessary", False)))
    return out


def epic_visual_groups(videos, n, seed=0, raw=RAW, n_options=4, context_s=(20.0, 120.0), min_gap=2.0):
    """n questions over the given video ids. Each asks for the action under way at tau_q; distractors are other
    narrations of the same clip that do not overlap tau_q."""
    from ..coupling.table import pilot_lib
    a = pilot_lib().load(Path(raw))[0]
    a = a[a.video_id.isin(set(videos))]
    rng = np.random.default_rng(seed)
    by_vid = {v: g.sort_values("s") for v, g in a.groupby("video_id")}
    vids = sorted(by_vid)
    out, tries = [], 0
    while len(out) < n and tries < 50 * n and vids:
        tries += 1
        g = by_vid[vids[rng.integers(len(vids))]]
        r = g.iloc[rng.integers(len(g))]
        if r.e - r.s < min_gap:
            continue
        tq = float(r.s + 0.5 * (r.e - r.s))
        c0 = max(0.0, tq - float(rng.uniform(*context_s)))
        c1 = tq + 2.0
        clip_acts = g[(g.s < c1) & (g.e > c0)]
        busy = clip_acts[(clip_acts.s <= tq) & (clip_acts.e >= tq)].narration.unique()
        if len(busy) != 1:
            continue
        distract = [x for x in clip_acts.narration.unique() if x not in busy]
        if len(distract) < n_options - 1:
            continue
        opts = list(rng.choice(distract, n_options - 1, replace=False)) + [r.narration]
        rng.shuffle(opts)
        ans = LETTERS[opts.index(r.narration)]
        out.append(_group(f"natv_{len(out):06d}", "NATV", r.video_id, (c0, c1), "What is the person doing now?",
                          opts, ans, tq, tq, False))
    return out
