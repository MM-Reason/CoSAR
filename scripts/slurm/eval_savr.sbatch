#!/bin/bash
#SBATCH --job-name=savr-eval
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
# Zero-shot (or any config) evaluation of one backbone on one SAVR-Bench pool, one controller, optional mute/blank,
# sharded; then scoring. Used for the baseline rows of Table main and the RQ1 diagnostics.
#   MODEL=minicpmo45 POOL=test_sub TIMINGS=retrospective,realtime,forward CTRL=immediate [MODE=mute|blank]
#   [NSHARDS=4 SHARD=0] [LIMIT=0] [TAG=v3_full] [CONFIG=configs/main/<model>_zeroshot.yaml] sbatch ... eval_savr.sbatch
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
MODEL=${MODEL:-minicpmo45}
CONFIG=${CONFIG:-configs/main/${MODEL}_zeroshot.yaml}
PY=$R/conda_envs/$(env_for $MODEL)/bin/python
POOL=${POOL:-test_sub}
CTRL=${CTRL:-immediate}
FLAG=""
[ "$MODE" = mute ] && FLAG=--mute
[ "$MODE" = blank ] && FLAG=--blank_frames
NAME=${CTRL}${MODE:+__$MODE}
OUT=$CODE/runs/baselines/${TAG:-v3_full}/$MODEL/$POOL/${NAME}${NSHARDS:+_s${SHARD:-0}of$NSHARDS}.jsonl
mkdir -p $(dirname $OUT)
$PY -m cosar.eval.savr --config $CONFIG --pool $POOL --timings ${TIMINGS:-retrospective,realtime,forward} \
  --controller $CTRL $FLAG --set data.bench_out=bench/out/v3_full ${SET:-} \
  --shard ${SHARD:-0} --nshards ${NSHARDS:-1} --limit ${LIMIT:-0} --out $OUT
$PY -m cosar.eval.score $OUT --boot 200 --out ${OUT%.jsonl}_score.json
echo "DONE $MODEL $POOL $NAME"
