"""StreamingBench, omni-source part (HF mjuicem/StreamingBench: StreamingBench/Omni_Source_Understanding.csv with
1,000 four-way questions, 250 per task: Emotion Recognition, Multimodal Alignment, Scene Understanding, Source
Discrimination; 200 videos, five questions each). question_id is '<task>_sample_<N>_<k>'; time_stamp (HH:MM:SS) is
the query time. The task zips are flattened by the download script into videos/sample_<N>_<Task_Underscored>.mp4
(Scene Understanding: suffix _1-25 or _26-50 by N). As in the official protocol the model sees the video from its start
to the query time and answers there, so items are posed at the end of the clip [0, time_stamp]."""
from pathlib import Path

from ._util import first_existing, hms_to_sec, letter_of, load_table, parse_options
from .base import Adapter, ExtItem

FIELDS = dict(qid="question_id", task="task_type", question="question", options="options", answer="answer",
              time="time_stamp")
OMNI_TASKS = ("Emotion Recognition", "Multimodal Alignment", "Scene Understanding", "Source Discrimination")


def video_name(qid, task):
    n = int(qid.split("_sample_")[1].split("_")[0])
    t = task.replace(" ", "_")
    if task == "Scene Understanding":
        t += "_1-25" if n <= 25 else "_26-50"
    return f"sample_{n}_{t}.mp4"


class StreamingBenchOmni(Adapter):
    name = "streamingbench_omni"
    group = "streaming"
    homepage = "https://github.com/THUNLP-MT/StreamingBench"

    def items(self, root, split="test"):
        root = Path(root)
        ann = first_existing(root / "Omni_Source_Understanding.csv", root / "StreamingBench" / "Omni_Source_Understanding.csv",
                             root / "annotations.json")
        for r in load_table(ann):
            task = str(r[FIELDS["task"]]).strip()
            if task not in OMNI_TASKS:
                continue
            qid = str(r[FIELDS["qid"]])
            options = parse_options(r.get(FIELDS["options"]))
            t = hms_to_sec(r[FIELDS["time"]])
            yield ExtItem(self.name, qid, first_existing(root / "videos" / video_name(qid, task)), r[FIELDS["question"]],
                          options, letter_of(r[FIELDS["answer"]], options), clip=(0.0, t), task=task)
