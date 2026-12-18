"""Merge the row shards of pipeline.sbatch (NSHARDS/SHARD) and score the merged predictions.

<run>/eval/<pool>/shards/<tag>[__mute]_s<i>of<N>.jsonl -> <run>/eval/<pool>/<tag>[__mute].jsonl, then
python -m cosar.eval.score <tag>.jsonl [--mute <tag>__mute.jsonl] --out <tag>_score.json for every tag without "__".
Stops with an error if a shard is missing, so a partial pool is never scored.

python scripts/merge_shards.py runs/qwen3omni30b_cosar [--pools test_sub test_natural dev] [--no-score]"""
import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PAT = re.compile(r"^(?P<tag>.+)_s(?P<i>\d+)of(?P<n>\d+)\.jsonl$")


def merge_pool(pdir):
    sdir = pdir / "shards"
    if not sdir.is_dir():
        return []
    found = defaultdict(dict)
    for f in sorted(sdir.glob("*.jsonl")):
        m = PAT.match(f.name)
        if m:
            found[(m["tag"], int(m["n"]))][int(m["i"])] = f
    counts = defaultdict(set)
    for tag, n in found:
        counts[tag].add(n)
    mixed = {t: sorted(ns) for t, ns in counts.items() if len(ns) > 1}
    if mixed:
        sys.exit(f"{sdir}: shards of different splits for {mixed}; remove the old ones")
    tags = []
    for (tag, n), parts in sorted(found.items()):
        missing = sorted(set(range(n)) - set(parts))
        if missing:
            sys.exit(f"{sdir}: {tag} is missing shards {missing} of {n}")
        out = pdir / f"{tag}.jsonl"
        rows = 0
        with open(out, "w") as fh:
            for i in range(n):
                for line in open(parts[i]):
                    if line.strip():
                        fh.write(line if line.endswith("\n") else line + "\n")
                        rows += 1
        print(f"{out}: {rows} rows from {n} shards")
        tags.append(tag)
    return tags


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pools", nargs="*", default=None)
    ap.add_argument("--no-score", action="store_true")
    args = ap.parse_args(argv)
    edir = Path(args.run) / "eval"
    pools = args.pools or sorted(p.name for p in edir.iterdir() if p.is_dir())
    for pool in pools:
        pdir = edir / pool
        tags = merge_pool(pdir)
        if args.no_score:
            continue
        for tag in tags:
            if "__" in tag:
                continue
            cmd = [sys.executable, "-m", "cosar.eval.score", str(pdir / f"{tag}.jsonl")]
            mute = pdir / f"{tag}__mute.jsonl"
            if mute.exists():
                cmd += ["--mute", str(mute)]
            cmd += ["--out", str(pdir / f"{tag}_score.json")]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
