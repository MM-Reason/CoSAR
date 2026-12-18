"""Check CIGT training groups before training: groups per family, videos, and no held-out sound class
(bench/out/partition.json) and no test or dev video. Exit code 1 on any violation.

  python bench/check_train_groups.py artifacts/cigt/khat_c1
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = Path(sys.argv[1])
    part = json.load(open(ROOT / "bench/out/partition.json"))
    held = set(part["heldout_classes"])
    other = set(part["pools"]["test"]) | set(part["pools"]["dev"])
    fam, vids, bad_cls, bad_vid = Counter(), set(), 0, 0
    for f in sorted(d.glob("*groups_train*.jsonl")):
        for line in open(f):
            if not line.strip():
                continue
            g = json.loads(line)
            fam[g["family"]] += 1
            vids.add(g["video_id"])
            cls = {a.get("cls") for a in g.get("assets", [])} | {g.get("sound_class")}
            bad_cls += bool(cls & held)
            bad_vid += bool(({g["video_id"]} | {a.get("video_id") for a in g.get("assets", [])}) & other)
    print(f"{d}: {sum(fam.values())} groups, {len(vids)} videos; " + ", ".join(f"{k} {v}" for k, v in sorted(fam.items())))
    print(f"groups with a held-out class: {bad_cls}; groups touching a test or dev video: {bad_vid}")
    sys.exit(1 if bad_cls or bad_vid or not fam else 0)


if __name__ == "__main__":
    main()
