#!/bin/bash
#SBATCH --job-name=cosar-ext
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=runs/logs/ext-%j.out
# External benchmarks (Tables ext_av and ext_gen) for one config, on the node that holds its checkpoint.
#   sbatch --nodelist=<node> --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml,BENCHMARKS="dave avhbench" ext.sbatch
# MUTE=1 zeroes the audio and writes <bench>__mute.jsonl (audio-necessity rate). EVAL_FROM=<name> takes ckpt and calib from another run; for zero-shot configs neither is passed.
# CONTROLLER=<tag> sets the answer controller of streaming items (PhoStream): immediate, trigger or distilled; default: the config's controller (CHA, replaced by its distilled stop head on open-ended items).
# PhoStream answers are scored afterwards by the LLM judge: python -m cosar.eval.judge <run>/ext/phostream.jsonl
# NSHARDS=4 SHARD=0..3 split the items of each benchmark over jobs (files <bench>_s<i>of4.jsonl; concatenate them into
# <bench>.jsonl before cosar.analysis.ext_table). NAME_SUFFIX=_trigger keeps runs with another controller apart.
# SELECTED_LAMBDA=1 uses stage3/calib_selected.json and its lambda (as pipeline.sbatch), for the CoSAR rows whose Table 2
# numbers were evaluated with the selected lambda. EXTRA="key=value ..." passes config overrides.
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
NAME=$(basename $CONFIG .yaml)${NAME_SUFFIX:-}
PY=$R/conda_envs/$(env_for $CONFIG)/bin/python
SRC=$COSAR_RUNS/${EVAL_FROM:-$(basename $CONFIG .yaml)}/stage3
CK=""; CB=""
[ -d $SRC/ckpt ] && CK="--ckpt $SRC/ckpt"
[ -f $SRC/calib.json ] && CB="--calib $SRC/calib.json"
SETL=""
if [ "${SELECTED_LAMBDA:-0}" = 1 ]; then
  CB="--calib $SRC/calib_selected.json"
  SETL="controller.lam=$($PY -c "import json; print(json.load(open('$SRC/calib_selected.json'))['lam'])")"
fi
for b in ${BENCHMARKS:-dave mmabench avhbench phostream streamingbench_omni dailyomni worldsense videomme}; do
  [ -d $R/data/external/$b ] || { echo "skip $b: $R/data/external/$b missing"; continue; }
  $PY -m cosar.eval.external_run --config $CONFIG --set ${EXTRA:-} $SETL --benchmark $b --root $R/data/external/$b $CK $CB --limit ${LIMIT:-0} \
    ${CONTROLLER:+--controller $CONTROLLER} ${MUTE:+--mute} ${NSHARDS:+--shard ${SHARD:-0} --nshards $NSHARDS} \
    --out $COSAR_RUNS/$NAME/ext/$b${MUTE:+__mute}${NSHARDS:+_s${SHARD:-0}of$NSHARDS}.jsonl || echo "EXT $b FAILED"
done
copy_home $NAME
