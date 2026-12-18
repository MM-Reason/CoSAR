"""AVHBench (conflict / hallucination; arXiv 2410.18325, github.com/kaist-ami/AVHBench). Public release: one QA json
(JSON list; save it as AVHBench_text.json) with video_id, task, text, label, and videos/<video_id>.mp4. Three yes/no
tasks (Video-driven Audio Hallucination, Audio-driven Video Hallucination, AV Matching; balanced Yes/No) are posed
with the options Yes / No; AV Captioning (free text) is skipped. There is no official script or prompt template, so
the text field is used verbatim. Reported per task: accuracy, F1 with Yes as the positive class, Yes rate; AVH = mean
accuracy of the three tasks (our aggregation)."""
from pathlib import Path

from ._util import first_existing, mean
from .base import Adapter, ExtItem, find_video, read_json_or_jsonl

FIELDS = dict(video="video_id", task="task", question="text", answer="label")
QA_FILES = ("AVHBench_text.json", "qa.json", "annotations.json")
YN = ["Yes", "No"]


class AVHBench(Adapter):
    name = "avhbench"
    group = "conflict"
    homepage = "https://github.com/kaist-ami/AVHBench"

    def items(self, root, split="test"):
        root = Path(root)
        qa = first_existing(*[root / f for f in QA_FILES]) or str(next(root.glob("*.json")))
        for i, r in enumerate(read_json_or_jsonl(qa)):
            ans = str(r[FIELDS["answer"]]).strip().lower()
            if ans not in ("yes", "no"):
                continue
            vid = str(r[FIELDS["video"]])
            yield ExtItem(self.name, f"{vid}/{i}", find_video(root, Path(vid).stem, subdirs=("videos", "", "video")),
                          r[FIELDS["question"]], list(YN), "A" if ans == "yes" else "B", task=str(r[FIELDS["task"]]))

    def aggregate(self, rows):
        out = super().aggregate(rows)
        tasks = sorted({r.get("task") for r in rows if r.get("task")})
        for task in tasks:
            sub = [r for r in rows if r.get("task") == task and "answer_pred" in r]
            yes = [r["answer_pred"] == "A" for r in sub]
            pos = [r["answer_true"] == "A" for r in sub]
            tp = sum(y and p for y, p in zip(yes, pos))
            prec, rec = tp / max(sum(yes), 1), tp / max(sum(pos), 1)
            out[f"f1/{task}"] = 2 * prec * rec / max(prec + rec, 1e-9)
            out[f"yes_rate/{task}"] = mean(yes)
        out["AVH"] = mean(out[f"task/{t}"] for t in tasks) if tasks else 0.0
        return out
