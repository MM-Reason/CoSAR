"""AV-ConfuseBench (conflict; arXiv 2511.10059, github.com/rikeilong/AVConfusion). Task 1 (audio-muted):
avconfusebench_test_m1.json, 73 yes/no questions on 73 videos ('Is there a <instrument> sound?') whose true answer is
always No, posed with the options Yes / No. Videos are not public and must be obtained from the authors; they are
looked up as confused_video/<video_id>.mp4 (naming unverified). Task 2 (free-form description judged by GPT) is not
used. Reported: Muted Acc (accuracy) and Yes rate (= 1 - accuracy, since every answer is No)."""
from pathlib import Path

from ._util import mean
from .base import Adapter, ExtItem, find_video, read_json_or_jsonl

FILE, VDIR = "avconfusebench_test_m1.json", "confused_video"


class AVConfuseBench(Adapter):
    name = "avconfusebench"
    group = "conflict"
    homepage = "https://github.com/rikeilong/AVConfusion"

    def items(self, root, split="test"):
        root = Path(root)
        path = root / FILE
        if not path.exists():
            return
        for i, r in enumerate(read_json_or_jsonl(path)):
            vid = str(r["video_id"])
            video = find_video(root, vid, subdirs=(VDIR, f"datasets/AVConfuseBench/{VDIR}", "videos", ""))
            ans = str(r.get("answer", "no")).strip().lower()
            yield ExtItem(self.name, f"muted/{vid}/{i}", video, str(r["question"]).strip(), ["Yes", "No"],
                          "A" if ans == "yes" else "B", task="muted", meta={"instruments": r.get("instruments")})

    def aggregate(self, rows):
        out = super().aggregate(rows)
        if rows and all("answer_pred" in r for r in rows):
            out["yes_rate"] = mean(r["answer_pred"] == "A" for r in rows)
        out["muted_acc"] = out["overall"]
        return out
