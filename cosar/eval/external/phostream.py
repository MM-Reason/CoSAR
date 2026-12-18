"""PhoStream (streaming; arXiv 2601.22575, github.com/Lucky-Lance/PhoStream, HF lucky-lance/PhoStream).
dataset/phostream_annotations.json is a list of 578 videos {video_path, verified_responses[]}; each of the 5,572
responses is one open-ended question with user_query, response (reference), timestamp_question (MM:SS), time_type
(instant 1,647 / backward 1,123 / forward 2,802), capability, and for forward items timestamp_proactive, the time at
which the evidence is available. Videos resolve as videos/<video_path> after setup_symlinks.py.
Official scoring (run_stream_eval.py): an instant or backward answer counts only in the second of the question; a
forward answer counts only in [timestamp_proactive, timestamp_proactive + 2 s] (earlier: EarlyResponse, later:
LateResponse, both 0); a counted answer gets the LLM-judge score 0-5 times 20 (cosar.eval.judge), and the headline is
the mean over all 5,572 questions."""
import math
from collections import Counter, defaultdict
from pathlib import Path

from ._util import first_existing, hms_to_sec, load_table, mean
from .base import Adapter, ExtItem


def timing_category(row):
    """valid / early / late under the official windows, at the 1 s resolution of the official timestamps. A forward
    answer given in the second of the question is not counted by the official script; it is reported as early."""
    s = math.floor(row["tau"] + 1e-6)
    if row.get("task") == "forward":
        ta = row["tau_ev"]
        return "early" if s < ta or s <= row["tau_q"] else ("late" if s > ta + 2 else "valid")
    return "valid" if s <= row["tau_q"] else "late"


class PhoStream(Adapter):
    name = "phostream"
    streaming = True
    open_ended = True
    group = "streaming"
    homepage = "https://github.com/Lucky-Lance/PhoStream"

    def items(self, root, split="test"):
        root = Path(root)
        ann = first_existing(root / "dataset" / "phostream_annotations.json", root / "phostream_annotations.json")
        for vi, v in enumerate(load_table(ann)):
            vp = str(v["video_path"])
            video = first_existing(root / "videos" / vp, root / vp)
            for j, q in enumerate(v.get("verified_responses", [])):
                typ = str(q.get("time_type", "")).lower()
                tq = hms_to_sec(q["timestamp_question"])
                ta = hms_to_sec(q.get("timestamp_proactive")) if typ == "forward" else tq
                yield ExtItem(self.name, f"{vi}/{j}", video, str(q["user_query"]), [], str(q.get("response", "")),
                              tau_q=tq, tau_ev=ta, task=typ,
                              meta={"capability": q.get("capability"), "scenario": vp.split("/")[0]})

    def score(self, item, prediction):
        return 0.0

    def aggregate(self, rows):
        out = {"n": len(rows)}
        cats = [timing_category(r) for r in rows]
        for typ in sorted({r.get("task", "") for r in rows}):
            c = Counter(cat for cat, r in zip(cats, rows) if r.get("task") == typ)
            n = max(sum(c.values()), 1)
            out.update({f"{k}/{typ}": c[k] / n for k in ("valid", "early", "late")})
        judged = [r for r in rows if "judge_score" in r]
        if judged:
            s100 = [20.0 * r["judge_score"] if cat == "valid" else 0.0 for cat, r in zip(cats, rows) if "judge_score" in r]
            out["PhoStream"] = mean(s100)
            out["n_judged"] = len(judged)
            by = defaultdict(list)
            for cat, r in zip(cats, rows):
                if "judge_score" in r:
                    by[r.get("task", "")].append(20.0 * r["judge_score"] if cat == "valid" else 0.0)
            out.update({f"score/{k}": mean(v) for k, v in sorted(by.items())})
        return out
