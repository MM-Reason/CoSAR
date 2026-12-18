"""AVTrace (synchronization / temporal binding). 34,114 train, 3,500 dev, 7,000 test. No public release was found
when this adapter was written, so the on-disk format is a guess: one <split>.jsonl per split under root."""
from pathlib import Path

from ._util import first_existing, letter_of, parse_options, pick, yes_no
from .base import Adapter, ExtItem, find_video, read_json_or_jsonl

FIELDS = dict(qid=("id", "item_id", "qid"), video=("video", "video_path"), audio=("audio", "audio_path"),
              task=("task", "task_type"), question="question", options="options", answer="answer",
              t0=("clip_start", "t0"), t1=("clip_end", "t1"))
SPLITS = {"test": "test", "dev": "dev", "val": "dev", "train": "train"}


class AVTrace(Adapter):
    name = "avtrace"
    group = "sync_binding"
    homepage = "https://arxiv.org/abs/2609.19991"

    def items(self, root, split="test"):
        root = Path(root)
        path = first_existing(root / f"{SPLITS.get(split, split)}.jsonl", root / f"{SPLITS.get(split, split)}.json")
        for i, r in enumerate(read_json_or_jsonl(path)):
            v = str(pick(r, FIELDS["video"], ""))
            video = first_existing(root / v) or find_video(root, Path(v).stem, subdirs=("videos", ""))
            a = pick(r, FIELDS["audio"])
            options = parse_options(r.get(FIELDS["options"]))
            ans = r[FIELDS["answer"]]
            ans = letter_of(ans, options) if options else str(ans)
            t0, t1 = pick(r, FIELDS["t0"]), pick(r, FIELDS["t1"])
            yield ExtItem(self.name, str(pick(r, FIELDS["qid"], i)), video, r[FIELDS["question"]], options, ans,
                          audio=first_existing(root / a) if a else None,
                          clip=(float(t0), float(t1)) if t0 is not None and t1 is not None else None,
                          task=str(pick(r, FIELDS["task"], "")))

    def score(self, item, prediction):
        if item.options:
            return super().score(item, prediction)
        gt = item.answer.strip().lower()
        if gt in ("yes", "no"):
            return float(yes_no(prediction) == gt)
        return float(prediction.strip().lower() == gt)
