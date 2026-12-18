"""Step 5: evidence-complete time and three query times per group (v3).

Query times are shared by all members of a group, so they carry no information about which member is shown:
  forward       = earliest relevant event of the group - U(1, 3) s   (before every insertion and every option action)
  real-time     = U(earliest relevant event + 0.5, latest tau_ev - 0.5)   (evidence complete for some members only)
  retrospective = latest tau_ev + U(0.5, 2) s
Relevant events: all insertion onsets of all members and the onsets of the actions named in the question or options;
an action already under way at the clip start counts from the clip start, and no query time falls in the first 2 s.
A query time is dropped (None) when it would fall within 2 s of the clip start or after the clip end.
Natural items (one member) use the span of their virtual group (virtual_first, virtual_last; bench/step2_natural.py)
in place of their own events, so that their query times do not depend on the answer either.
Also writes a present-tense form of the question and options for forward and real-time queries, strips stray
punctuation from option narrations and rewrites "<sound> sounds" as "<sound> is heard" (F8).

  python bench/step5_query_times.py --in_dir bench/out/v2_local --out_dir bench/out/v3_local
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coupling_estimation"))
from coupling_lib import load  # noqa: E402

STREAM_Q = [(r"^Which visible action produced the (.+)\?$", r"Which visible action produces the \1?"),
            (r"^Which sound came from the action (.+)\?$", r"Which sound comes from the action \1?"),
            (r"^When did the (.+) occur relative to (.+)\?$", r"When does the \1 occur relative to \2?"),
            (r"^How many times did the (.+) occur while the person was doing (.+)\?$",
             r"How many times does the \1 occur while the person is doing \2?")]
STREAM_OPT = {"after it ended": "after it ends", "while it was under way": "while it is under way",
              "before it started": "before it starts"}


def clean(s):
    return re.sub(r"[.\s]+$", "", s.strip())


def fix_question(q):
    return q.replace(" sound sounds,", " sound is heard,")


def stream_form(q):
    for a, b in STREAM_Q:
        if re.match(a, q):
            return re.sub(a, b, q)
    return q


def action_onsets(g, A):
    acts = A[(A.video_id == g["video_id"]) & (A.e > g["clip"][0]) & (A.s < g["clip"][1])]
    by = {}
    for _, r in acts.iterrows():
        by.setdefault(clean(r.narration), []).append(float(r.s))
    names = [clean(o) for o in g["options"]]
    for k in ("action", "source_action"):
        if k in g:
            names.append(clean(g[k]))
    out = []
    for n in names:
        if n in by:
            out.append(min(by[n]))
    if "action_s" in g:
        out.append(float(g["action_s"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=Path, default=ROOT / "bench/out/v2_local")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "bench/out/v3_local")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    A, *_ = load(ROOT / "data/raw")
    for f in sorted(a.in_dir.glob("f*_groups_*.jsonl")):
        gs = [json.loads(l) for l in open(f)]
        n_drop = {"forward": 0, "realtime": 0, "retrospective": 0}
        with open(a.out_dir / f.name, "w") as fo:
            for g in gs:
                c0, c1 = g["clip"]
                g["options"] = [clean(o) for o in g["options"]]
                g["question"] = fix_question(g["question"])
                g["question_stream"] = stream_form(g["question"])
                g["options_stream"] = [STREAM_OPT.get(o, o) for o in g["options"]]
                ins = [i["t"] for m in g["members"] for i in m["inserts"]] + [e["t"] for m in g["members"] for e in m.get("events", [])]
                e_min = max(min(ins + action_onsets(g, A)), c0)
                ev_max = max(m["tau_ev"] for m in g["members"])
                if "virtual_first" in g:
                    e_min, ev_max = max(g["virtual_first"], c0), max(g["virtual_last"], ev_max)
                q = {"forward": e_min - rng.uniform(1, 3), "retrospective": min(ev_max + rng.uniform(0.5, 2), c1),
                     "realtime": rng.uniform(max(e_min + 0.5, c0 + 2), ev_max - 0.5) if ev_max - max(e_min + 0.5, c0 + 2) > 0.5 else None}
                if q["forward"] < c0 + 2:
                    q["forward"] = None
                if q["retrospective"] < ev_max:
                    q["retrospective"] = None
                for k, v in q.items():
                    if v is None:
                        n_drop[k] += 1
                q = {k: (round(float(v), 3) if v is not None else None) for k, v in q.items()}
                g["query_times"] = q
                g["first_relevant_event"] = round(float(e_min), 3)
                for m in g["members"]:
                    m["query_times"] = dict(q)
                    m["complete_at_query"] = {k: (v is not None and m["tau_ev"] <= v) for k, v in q.items()}
                fo.write(json.dumps(g) + "\n")
        print(f.name, len(gs), "dropped", n_drop)


if __name__ == "__main__":
    main()
