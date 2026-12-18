#!/bin/bash
#SBATCH --job-name=cosar-check
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=runs/logs/check-%j.out
# Run first, once per backbone: wrapper check (streaming = full pass, CPA path = plain attention with a flat prior),
# then the head ranking of the zero-shot backbone on dev for cpa.head_index_file.
#   sbatch --export=ALL,MODEL=minicpmo45 gpu_checks.sbatch
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
MODEL=${MODEL:-minicpmo45}
PY=$R/conda_envs/$(env_for $MODEL)/bin/python
mkdir -p runs/checks artifacts/heads
$PY scripts/checks/check_backbone.py --config configs/main/${MODEL}_cosar.yaml --set cpa.head_index_file=null | tee runs/checks/$MODEL.json
$PY -m cosar.eval.attention --config configs/main/${MODEL}_zeroshot.yaml --mode heads --pool dev --limit ${LIMIT:-200} \
  --out artifacts/heads/$MODEL.json
