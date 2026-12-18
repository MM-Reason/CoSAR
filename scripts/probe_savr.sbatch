#!/bin/bash
#SBATCH --job-name=savr-probe
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=runs/logs/probe-%A_%a.out
# Single-cue probes of benchmark step 4 (bench/step4_probes.py) with a zero-shot omni model: the full input, audio only
# (frames replaced by black frames) and frames only (audio muted; member 0 only, since all members see the same input), on the train, dev and test pools of bench v3.
# Array task i = pool (i / 3) x probe (i % 3). One JSONL row per member and query timing with gid, k, timing, tau_q,
# answer_pred, answer_true, tau (response time on the paused clock), probs.
#   sbatch --export=ALL,MODEL=minicpmo45 scripts/probe_savr.sbatch
# Optional: TIMINGS=retrospective (default; all three: retrospective,realtime,forward), NSHARDS/SHARD, LIMIT,
# SET="data.bench_out=bench/out/v3_full" (config overrides), TAG (output subfolder, e.g. v3_full),
# POOLS_LIST (space-separated pools in place of "train dev test", e.g. "dev_natural test_natural").
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
MODEL=${MODEL:-minicpmo45}
CONFIG=configs/main/${MODEL}_zeroshot.yaml
PY=$R/conda_envs/$(env_for $MODEL)/bin/python
POOLS=(${POOLS_LIST:-train dev test})
PROBES=(full audio_only frames_only)
i=${SLURM_ARRAY_TASK_ID:-0}
POOL=${POOLS[$((i / 3))]}
PROBE=${PROBES[$((i % 3))]}
FLAG=""
[ "$PROBE" = audio_only ] && FLAG=--audio_only
[ "$PROBE" = frames_only ] && FLAG="--frames_only --first_member"
OUT=$CODE/runs/probes/${TAG:+$TAG/}$MODEL/$POOL/${PROBE}${NSHARDS:+_s${SHARD:-0}of$NSHARDS}.jsonl
mkdir -p $(dirname $OUT)
$PY -m cosar.eval.savr --config $CONFIG --pool $POOL --timings ${TIMINGS:-retrospective} --controller immediate $FLAG ${SET:+--set $SET} \
  --shard ${SHARD:-0} --nshards ${NSHARDS:-1} --limit ${LIMIT:-0} --out $OUT
$PY -m cosar.eval.score $OUT --boot 200 --out ${OUT%.jsonl}_score.json
echo "DONE $MODEL $POOL $PROBE"
