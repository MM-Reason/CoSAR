"""DAVE (synchronization and binding; arXiv 2503.09321, HF gorjanradevski/dave). Annotation files epic.json and
ego4d.json (JSON lists, 854 and 1,572 items) with media under epic_files/ and ego4d_files/ (unzipped from epic.zip and
ego4d.zip; the paths in the json are relative to root). Only the multimodal question (audio_visual_alignment, video
with the overlaid sound) is evaluated, with the official question text; option E is 'none of the above'.
Headline numbers follow the official evaluation: DAVE = pooled accuracy over all items of both splits (three
question types), DAVE-Sync = accuracy on type 'regular' (multimodal synchronisation). EPIC items whose video belongs to
our training pool (root/exclude_videos.txt, written by the download script) are flagged seen_video; the paper reports
the clean set without them."""
from collections import defaultdict
from pathlib import Path

from ._util import first_existing, letter_of, load_table, mean
from .base import Adapter, ExtItem

QUESTION = ("What is the person doing when the {sound} sound is heard in the background? Note that the sound might not "
            "be present in the video, in which case the correct answer would be 'None of the above'.")
FILES = ("epic.json", "ego4d.json")


def _excluded(root):
    p = Path(root) / "exclude_videos.txt"
    return {l.split()[0] for l in open(p) if l.strip()} if p.exists() else set()


class DAVE(Adapter):
    name = "dave"
    group = "sync_binding"
    homepage = "https://github.com/gorjanradevski/dave"

    def items(self, root, split="test"):
        root = Path(root)
        excl = _excluded(root)
        for fn in FILES:
            path = root / fn
            if not path.exists():
                continue
            src = fn.split(".")[0]
            for n, r in enumerate(load_table(path)):
                cm = r["choice_metadata"]["audio_visual_alignment"]
                options = [str(o) for o in cm["choices"]]
                vid = str(r.get("video_id", n))
                yield ExtItem(self.name, f"{src}/{vid}/{n}", first_existing(root / r["video_with_overlayed_audio_path"]),
                              QUESTION.format(sound=str(r.get("audio_class", "")).replace("_", " ")), options,
                              letter_of(int(cm["ground_truth"]), options), task=str(r.get("type", "")),
                              meta={"source": src, "video_id": vid, "seen_video": src == "epic" and vid in excl})

    def aggregate(self, rows):
        out = super().aggregate(rows)
        clean = [r for r in rows if not (r.get("meta") or {}).get("seen_video")]
        for tag, rs in (("", rows), ("_clean", clean)):
            out[f"DAVE{tag}"] = mean(r["score"] for r in rs)
            out[f"DAVE_Sync{tag}"] = mean(r["score"] for r in rs if r.get("task") == "regular")
            out[f"n{tag}"] = len(rs)
            out[f"n_sync{tag}"] = sum(r.get("task") == "regular" for r in rs)
            by = defaultdict(list)
            for r in rs:
                by[(r.get("meta") or {}).get("source", "")].append(r["score"])
            out.update({f"source/{k}{tag}": mean(v) for k, v in sorted(by.items())})
        return out
