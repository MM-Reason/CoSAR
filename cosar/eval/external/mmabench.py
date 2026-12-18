"""MMA-Bench (conflict; arXiv 2511.22826, HF dghadiya/MMA-Bench). File mma_bench_va_alignment.jsonl: each AudioSet
clip has a visual and an audio question (and a yes/no match question, not used) under misalignment_type 'baseline'
(aligned, 762 clips) and 'replace_diff' (the audio track replaced by another clip's audio, 594 clips). Videos are not
released: scripts/download/prepare_mma.py cuts every source (ytid, start, end) to sources/<ytid>_<start>.mp4, and a
misaligned item reads its frames from the visual source and its audio from the audio source.
The official question asks for one of 49 class names; our letter readout uses four options per question: the gold
class, the answer of the clip's other-modality question when it differs (in misaligned clips, the conflicting answer),
and random classes (seed = item id). Reported: accuracy per focus (visual, audio) and condition (aligned, misaligned);
MMA = mean of the four; follows_other_modality = share of misaligned items answered with the conflicting class."""
import random
import re
from pathlib import Path

from ._util import first_existing, load_table, mean
from .base import LETTERS, Adapter, ExtItem

FILE = "mma_bench_va_alignment.jsonl"
COND = {"baseline": "aligned", "replace_diff": "misaligned"}
N_OPTIONS = 4


def source_stem(src):
    return f"{src['ytid']}_{int(float(src['start']))}"


def _classes(prompt):
    m = re.search(r"Options:\s*(.*?)\.\s*Answer", prompt, re.S)
    return [c.strip() for c in m.group(1).split(",")] if m else []


def _show(c):
    return c.replace("_", " ")


class MMABench(Adapter):
    name = "mmabench"
    group = "conflict"
    homepage = "https://cskyl.github.io/MMA-Bench"

    def items(self, root, split="test"):
        root = Path(root)
        allrows = load_table(root / FILE)
        by_id = {int(r["id"]): r for r in allrows}
        rows = [r for r in allrows if r.get("question_type") in ("visual", "audio") and r.get("misalignment_type") in COND]
        for r in rows:
            vs, au = source_stem(r["visual_source"]), source_stem(r["audio_source"])
            cond, focus = COND[r["misalignment_type"]], r["question_type"]
            classes = _classes(r["prompt"])
            gold = r["answer"]
            # the release lists each clip as consecutive ids (visual, audio, match)
            twin = by_id.get(int(r["id"]) + (1 if focus == "visual" else -1), {})
            other = twin.get("answer") if twin.get("question_type") in ("visual", "audio") else None
            rng = random.Random(int(r["id"]))
            opts = [gold] + ([other] if other and other != gold else [])
            pool = [c for c in classes if c not in opts]
            opts += rng.sample(pool, N_OPTIONS - len(opts))
            rng.shuffle(opts)
            question = r["prompt"].split(" Options:")[0].strip()
            video = first_existing(root / "sources" / f"{vs}.mp4")
            audio = None if au == vs else first_existing(root / "sources" / f"{au}.mp4")
            yield ExtItem(self.name, f"{r['id']}", video, question, [_show(o) for o in opts], LETTERS[opts.index(gold)],
                          audio=audio, task=f"{focus}/{cond}",
                          meta={"visual": vs, "audio": au, "conflict_letter": LETTERS[opts.index(other)]
                                if other and other != gold else None})

    def aggregate(self, rows):
        out = super().aggregate(rows)
        cells = [f"{f}/{c}" for f in ("visual", "audio") for c in ("aligned", "misaligned")]
        accs = {c: mean(r["score"] for r in rows if r.get("task") == c) for c in cells}
        out.update({f"acc/{c}": v for c, v in accs.items()})
        out["MMA"] = mean(accs.values())
        conf = [r for r in rows if (r.get("meta") or {}).get("conflict_letter") and r.get("task", "").endswith("/misaligned")]
        if conf and all("answer_pred" in r for r in conf):
            out["follows_other_modality"] = mean(r["answer_pred"] == r["meta"]["conflict_letter"] for r in conf)
        return out
