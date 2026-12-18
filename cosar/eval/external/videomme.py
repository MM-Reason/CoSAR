"""Video-MME evaluated with the audio track kept in the video file. 2,700 MCQ over 900 videos
(short <2 min, medium 4-15 min, long 30-60 min). The task field is '<duration>/<task_type>'."""
from collections import defaultdict
from pathlib import Path

from ._util import first_existing, letter_of, load_table, mean, parse_options
from .base import Adapter, ExtItem, find_video

FIELDS = dict(video_id="video_id", youtube_id="videoID", qid="question_id", duration="duration", domain="domain",
              sub_category="sub_category", task="task_type", question="question", options="options", answer="answer")


class VideoMME(Adapter):
    """durations: the subsets to evaluate; the paper uses the short subset (900 questions on 300 videos)."""
    name = "videomme"
    group = "general"
    homepage = "https://video-mme.github.io"

    def __init__(self, durations=("short",)):
        self.durations = durations

    def items(self, root, split="test"):
        root = Path(root)
        ann = first_existing(root / "annotations.json", root / "videomme" / "test-00000-of-00001.parquet",
                             root / "hf" / "videomme" / "test-00000-of-00001.parquet")
        for r in load_table(ann):
            if self.durations and str(r.get(FIELDS["duration"], "")) not in self.durations:
                continue
            stem = str(r[FIELDS["youtube_id"]])
            video = find_video(root, stem, subdirs=("data", "videos", ""))
            options = parse_options(r[FIELDS["options"]])
            dur = str(r.get(FIELDS["duration"], ""))
            yield ExtItem(self.name, str(r[FIELDS["qid"]]), video, r[FIELDS["question"]], options,
                          letter_of(r[FIELDS["answer"]], options), task=f"{dur}/{r.get(FIELDS['task'], '')}",
                          meta={"duration": dur, "domain": r.get(FIELDS["domain"]),
                                "sub_category": r.get(FIELDS["sub_category"]), "video_id": r.get(FIELDS["video_id"])})

    def aggregate(self, rows):
        out = super().aggregate(rows)
        by = defaultdict(list)
        for r in rows:
            if r.get("task"):
                by[r["task"].split("/")[0]].append(r["score"])
        out.update({f"duration/{k}": mean(v) for k, v in sorted(by.items())})
        return out
