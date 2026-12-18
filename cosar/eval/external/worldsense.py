"""WorldSense (general; arXiv 2502.04326, HF honglyhly/WorldSense). worldsense_qa.json is a dict {video_id: {domain,
duration, ..., task0: {task_domain, task_type, question, answer, candidates}, task1, ...}} with 3,172 questions on
1,662 videos; videos/<video_id>.mp4 carry the audio track. Metric: accuracy, micro average."""
import json
from pathlib import Path

from ._util import letter_of, parse_options
from .base import Adapter, ExtItem, find_video


class WorldSense(Adapter):
    name = "worldsense"
    group = "general"
    homepage = "https://jaaackhongggg.github.io/WorldSense/"

    def items(self, root, split="test"):
        root = Path(root)
        data = json.load(open(root / "worldsense_qa.json"))
        for vid, v in data.items():
            video = find_video(root, str(vid), subdirs=("videos", "", "worldsense_videos"))
            keys = sorted((k for k in v if k.startswith("task") and isinstance(v[k], dict)),
                          key=lambda k: int(k[4:]) if k[4:].isdigit() else 0)
            for k in keys:
                t = v[k]
                options = parse_options(t["candidates"])
                yield ExtItem(self.name, f"{vid}_{k}", video, t["question"], options, letter_of(t["answer"], options),
                              task=str(t.get("task_type", "")),
                              meta={"domain": v.get("domain"), "task_domain": t.get("task_domain"),
                                    "duration": v.get("duration")})
