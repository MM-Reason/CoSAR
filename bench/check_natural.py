"""Recompute every label of the natural part (release/savr_<pool>_natural.jsonl) from the raw EPIC annotations and check
the construction rules of bench/step2_natural.py; exits with 1 on any violation. Also writes a readable sample for a
spot check against the videos (natural/sample_check.md).

  python bench/check_natural.py --dir bench/out/v3_full
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coupling_estimation"))
from coupling_lib import load  # noqa: E402

EDGE = 2.0


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def f3_labels(t, d, s, e):
    out = []
    if s - 6 <= t <= s - 2 - d:
        out.append("before it started")
    if s + 0.75 <= t <= e - 0.75 - d:
        out.append("while it was under way")
    if e + 2 <= t <= e + 6:
        out.append("after it ended")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "bench/out/v3_full")
    ap.add_argument("--n_sample", type=int, default=12)
    a = ap.parse_args()
    A, S, _, _, _ = load(ROOT / "data/raw")
    part = json.load(open(ROOT / "bench/out/partition.json"))
    byA = {v: g for v, g in A.groupby("video_id")}
    byS = {v: g for v, g in S.groupby("video_id")}
    bad, n, seen, sample = Counter(), Counter(), set(), []
    rng = np.random.default_rng(0)
    for pool in ("test", "dev"):
        f = a.dir / "release" / f"savr_{pool}_natural.jsonl"
        gs = [json.loads(l) for l in open(f)]
        pick = set(rng.choice(len(gs), size=min(a.n_sample * 2, len(gs)), replace=False)) if pool == "test" else set()
        for i, g in enumerate(gs):
            n[(pool, g["family"])] += 1
            vid, (c0, c1), m = g["video_id"], g["clip"], g["members"][0]
            ga, gs_ = byA[vid], byS[vid]
            clip = ga[(ga.e > c0) & (ga.s < c1)]
            ev = m["events"][0]
            t, d = ev["t"], ev["e"] - ev["t"]

            def fail(k):
                bad[k] += 1
                if bad[k] <= 3:
                    print("FAIL", k, g["gid"])

            if vid not in part["pools"][pool]:
                fail("video_not_in_pool")
            if (g["family"], vid, round(t, 2)) in seen:
                fail("duplicate_sound")
            seen.add((g["family"], vid, round(t, 2)))
            row = gs_[(gs_.s - t).abs() < 1e-3]
            if not len(row) or row["class"].iloc[0] != ev["cls"] or ev["cls"] != g["sound_class"]:
                fail("sound_not_in_annotation")
            same = gs_[(gs_["class"] == ev["cls"]) & ((gs_.s - t).abs() > 1e-3) & (gs_.e > c0 - EDGE + 1e-3) & (gs_.s < c1 + EDGE - 1e-3)]
            if len(same):
                fail("other_same_class_in_clip")
            if not (c0 < t < c1):
                fail("sound_outside_clip")
            if "ABCD"[g["options"].index(m["label"])] != m["answer"]:
                fail("answer_letter")
            q = m["query_times"]
            if q["forward"] is not None and not (c0 + 2 <= q["forward"] < min(t, g["virtual_first"])):
                fail("forward_after_evidence")
            if q["retrospective"] is not None and not (m["tau_ev"] <= q["retrospective"] <= c1):
                fail("retrospective_before_evidence")
            if g["family"] == "F3":
                Ar = clip[clip.narration.str.strip() == g["action"].strip()]
                if len(Ar) != 1 or abs(Ar.s.iloc[0] - g["action_s"]) > 1e-3:
                    fail("anchor_not_unique")
                    continue
                labs = f3_labels(t, d, Ar.s.iloc[0], Ar.e.iloc[0])
                if labs != [m["label"]]:
                    fail("f3_label")
                D = Ar.e.iloc[0] - Ar.s.iloc[0]
                if abs(g["virtual_first"] - (t - 6 - D)) > 1e-2 or c0 > t - 6 - D - 4 + 1e-3 or c1 < t + 6 + D + 4 - 1e-3:
                    fail("f3_window_not_sound_centred")
                ctx = f'A = "{g["action"]}" {mmss(Ar.s.iloc[0])}-{mmss(Ar.e.iloc[0])}'
            else:
                acts = [o for o in g["options"] if o != "none of the visible actions"]
                for o in acts:
                    if (clip.narration.str.strip() == o.strip()).sum() != 1:
                        fail("f1_option_not_unique")
                Sr = clip[clip.narration.str.strip() == m["label"].strip()]
                if len(Sr) != 1 or not (Sr.s.iloc[0] - 0.5 <= t <= Sr.e.iloc[0] + 1.0):
                    fail("f1_source_timing")
                    continue
                if m["eta"] < 0.6:
                    fail("f1_eta")
                ctx = "; ".join(f'"{o}" {mmss(clip[clip.narration.str.strip() == o.strip()].s.iloc[0])}' for o in acts)
            if i in pick and sum(1 for s_ in sample if s_[0] == g["family"]) < a.n_sample:
                sample.append((g["family"], g["gid"], vid, f"{mmss(c0)}-{mmss(c1)}", f'{ev["cls"]} at {mmss(t)}', ctx,
                               g["question"], m["label"]))
    print("items", dict(n))
    print("violations", dict(bad) or "none")
    out = a.dir / "natural/sample_check.md"
    with open(out, "w") as fo:
        fo.write("# Natural part: spot-check sample (test pool, seed 0)\n\nTimes are video times (min:s). "
                 "Check by playing the clip around the sound: the sound class at that moment, and the label.\n\n")
        fo.write("| Family | gid | Video | Clip | Sound | Actions | Question | Label |\n|---|---|---|---|---|---|---|---|\n")
        for r in sorted(sample):
            fo.write("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |\n")
    print("sample ->", out)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
