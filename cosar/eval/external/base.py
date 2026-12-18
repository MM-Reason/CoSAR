"""Common interface of the external benchmark adapters (Tables ext_av and ext_gen).

An adapter turns the files of one benchmark into ExtItem records and scores predictions. Offline benchmarks set
tau_q=None: the whole clip is streamed and the question is posed at its end (a retrospective query). Streaming
benchmarks set tau_q to the query time inside the video, and the evaluation runs the configured answer controller."""
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Optional

LETTERS = "ABCDEFGHIJ"


@dataclass
class ExtItem:
    benchmark: str
    item_id: str
    video: Optional[str]
    question: str
    options: list
    answer: str
    audio: Optional[str] = None
    tau_q: Optional[float] = None
    tau_ev: Optional[float] = None
    clip: Optional[tuple] = None
    task: str = ""
    meta: dict = field(default_factory=dict)

    def to_json(self):
        return json.dumps(asdict(self))


def parse_letter(text, n_options):
    """First standalone option letter in a free-form response, or the option whose text the response repeats."""
    text = (text or "").strip()
    m = re.search(r"\b([A-%s])\b" % LETTERS[max(n_options, 1) - 1], text)
    return m.group(1) if m else ""


def strip_letter(option):
    return re.sub(r"^\s*\(?[A-J][\.\):]\s*", "", option).strip()


class Adapter:
    name = "base"
    streaming = False
    open_ended = False
    group = ""
    homepage = ""

    def items(self, root: Path, split: str = "test") -> Iterator[ExtItem]:
        raise NotImplementedError

    def score(self, item: ExtItem, prediction: str) -> float:
        if item.options:
            return float(parse_letter(prediction, len(item.options)) == item.answer)
        return float(prediction.strip().lower() == item.answer.strip().lower())

    def aggregate(self, rows):
        """rows: dicts with keys task and score. Overall mean plus one mean per task."""
        by = defaultdict(list)
        for r in rows:
            by[r.get("task", "")].append(r["score"])
        out = {"overall": sum(r["score"] for r in rows) / max(len(rows), 1), "n": len(rows)}
        out.update({f"task/{k}": sum(v) / len(v) for k, v in sorted(by.items()) if k})
        return out


def read_json_or_jsonl(path: Path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in open(path) if l.strip()]
    data = json.load(open(path))
    return data if isinstance(data, list) else data.get("data", data)


def find_video(root: Path, stem: str, subdirs=("", "videos", "video")):
    for sd in subdirs:
        for ext in (".mp4", ".mkv", ".webm", ".avi", ".mov", ".MP4"):
            p = Path(root) / sd / f"{stem}{ext}"
            if p.exists():
                return str(p)
    return None
