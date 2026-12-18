"""Daily-Omni (general). 1,197 four-way MCQ over 684 YouTube clips of 30 s / 60 s, six task types."""
from pathlib import Path

from ._util import first_existing, letter_of, parse_options, pick
from .base import Adapter, ExtItem, find_video, read_json_or_jsonl

FIELDS = dict(question="Question", options="Choice", answer="Answer", video="video_id", task="Type",
              duration="video_duration", category="content_parent_category")


class DailyOmni(Adapter):
    name = "dailyomni"
    group = "general"
    homepage = "https://github.com/Lliar-liar/Daily-Omni"

    def items(self, root, split="test"):
        root = Path(root)
        rows = read_json_or_jsonl(root / "qa.json")
        for i, r in enumerate(rows):
            vid = str(r[FIELDS["video"]])
            d = root / "Videos" / vid
            video = first_existing(d / f"{vid}_video.mp4") or find_video(root / "Videos", vid)
            audio = first_existing(d / f"{vid}_audio.wav", d / f"{vid}.wav")
            options = parse_options(r.get(FIELDS["options"]))
            yield ExtItem(self.name, f"{vid}_{i}", video, r[FIELDS["question"]], options,
                          letter_of(r[FIELDS["answer"]], options), audio=audio, task=r.get(FIELDS["task"], ""),
                          meta={"duration": r.get(FIELDS["duration"]), "category": r.get(FIELDS["category"])})
