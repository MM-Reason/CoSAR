"""Prints the sbatch commands for the rows of configs/MANIFEST.tsv (it submits nothing). Checkpoints live on the node
that trained them, so all runs of one backbone are pinned to one node (--node_<backbone>).

python scripts/launch.py --tables tab:main,tab:abl_cpa --node_minicpmo45 <node1> --node_qwen25omni7b <node2> \
    --node_qwen3omni30b <node3> > runs/submit.sh"""
import argparse
import csv
import re
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


def backbone_of(cfg):
    for b in ("minicpmo45", "qwen25omni7b", "qwen3omni30b", "stub"):
        if b in cfg:
            return b
    return "minicpmo45"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=None, help="comma-separated prefixes of table_or_figure, e.g. tab:main,fig:sensitivity")
    ap.add_argument("--configs", default=None, help="regex on the config path")
    ap.add_argument("--pools", default="test_sub test_natural")
    ap.add_argument("--node_minicpmo45", default=None)
    ap.add_argument("--node_qwen25omni7b", default=None)
    ap.add_argument("--node_qwen3omni30b", default=None)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(CODE / "configs/MANIFEST.tsv"), delimiter="\t"))
    print('#!/bin/bash\ncd "$(dirname "$0")/.."')
    seen = set()
    for r in rows:
        if args.tables and not any(r["table_or_figure"].startswith(t) for t in args.tables.split(",")):
            continue
        if args.configs and not re.search(args.configs, r["config"]):
            continue
        if r["config"] in seen or r["config"].startswith("smoke/"):
            continue
        seen.add(r["config"])
        cfg = "configs/" + r["config"]
        bb = backbone_of(r["config"])
        node = getattr(args, f"node_{bb}", None)
        st = r["stages"]
        m = re.search(r"ckpt of ([\w/]+)", st)
        env = [f"CONFIG={cfg}", f"CONTROLLERS=\"{r['controllers_evaluated']}\"", f"POOLS=\"{args.pools}\""]
        stages = ":".join(t.strip() for t in st.split("eval")[0].split(",") if t.strip() in ("1", "2", "3"))
        twin = re.sub(r"_cha1$", "_cha0", Path(r["config"]).stem) if "shares training" in st else None
        if twin:
            env.append(f"EVAL_FROM={twin}")
            m = True
        elif stages:
            env.append(f"STAGES={stages}")
        if m and not twin:
            env.append(f"EVAL_FROM={Path(m.group(1)).stem}")
        if re.search(r"main/\w+_(zeroshot|cosar)\.yaml", r["config"]):
            env.append("ANALYSIS=1")
        if "dev and test" in st:
            env[2] = f"POOLS=\"dev {args.pools}\"" if "dev" not in args.pools.split() else env[2]
        dep = "" if not m else "  # after the run it reads has finished"
        nodeflag = f" --nodelist={node}" if node else ""
        print(f"sbatch{nodeflag} --export=ALL,{','.join(env)} scripts/slurm/pipeline.sbatch{dep}")


if __name__ == "__main__":
    main()
