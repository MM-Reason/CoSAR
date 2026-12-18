"""Merge the sharded zero-shot baseline outputs (runs/baselines/v3_full/<model>/<pool>/<ctrl>[__mute][_sXofN].jsonl)
into the layout read by cosar.analysis (runs/<model>_zeroshot/eval/<pool>/<tag>.jsonl) and score each file.

oracle.jsonl = retrospective rows of the immediate run (the evidence is complete at the query time, so both controllers
answer at tau_q) + the realtime and forward rows of the oracle run. Rows taken from the immediate run carry
from_immediate=True.

python scripts/merge_zeroshot_baselines.py [--src runs/baselines/v3_full] [--dst runs]"""
import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path


def read(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += [json.loads(line) for line in open(f)]
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{path}: {len(rows)} rows")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/baselines/v3_full")
    ap.add_argument("--dst", default="runs")
    ap.add_argument("--no-score", action="store_true")
    args = ap.parse_args(argv)
    for mdir in sorted(Path(args.src).iterdir()):
        for pdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            out = Path(args.dst) / f"{mdir.name}_zeroshot" / "eval" / pdir.name
            imm = read(f"{pdir}/immediate.jsonl") + read(f"{pdir}/immediate_s*of*.jsonl")
            mute = read(f"{pdir}/immediate__mute*.jsonl")
            orc = [r for r in read(f"{pdir}/oracle*.jsonl") if r["timing"] != "retrospective"]
            retro = [dict(r, controller="oracle", from_immediate=True) for r in imm if r["timing"] == "retrospective"]
            files = {"immediate.jsonl": imm, "immediate__mute.jsonl": mute, "oracle.jsonl": retro + orc}
            for name, rows in files.items():
                if not rows:
                    continue
                write(out / name, rows)
                if not args.no_score:
                    subprocess.run([sys.executable, "-m", "cosar.eval.score", str(out / name), "--boot", "200",
                                    "--out", str(out / name.replace(".jsonl", "_score.json"))], check=True)


if __name__ == "__main__":
    main()
