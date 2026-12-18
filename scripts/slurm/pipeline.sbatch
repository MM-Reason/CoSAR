#!/bin/bash
#SBATCH --job-name=cosar
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=runs/logs/slurm-%j.out
# One config end to end on one node: stages, evaluation with each controller tag, input ablations, scoring, copy home.
# sbatch --nodelist=<node> --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml,STAGES=1:2:3,CONTROLLERS="cha;immediate" pipeline.sbatch
# Optional: POOLS="test dev", MUTE=1 (muted run of the first controller), BLANK=0, REAL=0 (real clock of the first
# controller), EVAL_FROM=<name> (reuse ckpt and calib of another run on this node), EXTRA="key=value ...", ANALYSIS=0,
# EVAL_ARGS="--gshard 0 --ngshards 2" (evaluate on every second group of the pool, whole groups),
# SELECTED_LAMBDA=1 (evaluate with stage3/calib_selected.json from cosar.eval.select_lambda and its lambda; the config's
# controller.lam would otherwise take precedence over the calibration file).
# EVAL=0 skips evaluation (training only). NSHARDS=8 SHARD=0..7 split the rows of each pool over jobs: predictions go to
# eval/<pool>/shards/<tag>[__mute]_s<i>of<N>.jsonl and are not scored; afterwards python scripts/merge_shards.py runs/<name>
# concatenates and scores them. Shard jobs need the checkpoint on their node (EVAL_FROM=<name>, or STAGES unset with
# SELECTED_LAMBDA=1). MUTE_TIMINGS=retrospective restricts the muted run to those rows (MuteGap pairs the rows present in
# both runs, so it is then the retrospective MuteGap of the main table).
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
NAME=$(basename $CONFIG .yaml)
PY=$R/conda_envs/$(env_for $CONFIG)/bin/python
RUN=$COSAR_RUNS/$NAME
SET=(--set ${EXTRA:-})
prev=""
CALIB=""
for s in ${STAGES//[,:]/ }; do
  case $s in
    1) $PY -m cosar.train.stage1 --config $CONFIG "${SET[@]}"; prev=$RUN/stage1/ckpt ;;
    2) $PY -m cosar.train.stage2 --config $CONFIG "${SET[@]}" --init_from $prev; prev=$RUN/stage2/ckpt ;;
    3) $PY -m cosar.train.stage3 --config $CONFIG "${SET[@]}" ${prev:+--init_from $prev}; prev=$RUN/stage3/ckpt; CALIB=$RUN/stage3/calib.json ;;
  esac
done
if [ -n "${EVAL_FROM:-}" ]; then
  prev=$COSAR_RUNS/$EVAL_FROM/stage3/ckpt
  CALIB=$COSAR_RUNS/$EVAL_FROM/stage3/calib.json
fi
if [ "${SELECTED_LAMBDA:-0}" = 1 ]; then
  CALIB=$COSAR_RUNS/${EVAL_FROM:-$NAME}/stage3/calib_selected.json
  prev=${prev:-$COSAR_RUNS/${EVAL_FROM:-$NAME}/stage3/ckpt}
  SET+=("controller.lam=$($PY -c "import json; print(json.load(open('$CALIB'))['lam'])")")
fi
FIRST=${CONTROLLERS%%;*}
SH=""; SFX=""; SUB=""
if [ -n "${NSHARDS:-}" ]; then
  SH="--shard ${SHARD:-0} --nshards $NSHARDS"; SFX=_s${SHARD:-0}of$NSHARDS; SUB=shards/
fi
[ "${EVAL:-1}" = 1 ] && for pool in ${POOLS:-test}; do
  O=$RUN/eval/$pool/$SUB
  mkdir -p $O
  for tag in ${CONTROLLERS//;/ }; do
    TR=""
    [ "$tag" = cha ] && TR=--trace
    $PY -m cosar.eval.savr --config $CONFIG "${SET[@]}" --pool $pool ${EVAL_ARGS:-} $SH --controller $tag ${prev:+--ckpt $prev} ${CALIB:+--calib $CALIB} \
      $TR --out $O$tag$SFX.jsonl
  done
  [ "${MUTE:-1}" = 1 ] && $PY -m cosar.eval.savr --config $CONFIG "${SET[@]}" --pool $pool ${EVAL_ARGS:-} $SH --controller $FIRST --mute ${MUTE_TIMINGS:+--timings $MUTE_TIMINGS} \
      ${prev:+--ckpt $prev} ${CALIB:+--calib $CALIB} --out $O${FIRST}__mute$SFX.jsonl
  [ "${BLANK:-0}" = 1 ] && $PY -m cosar.eval.savr --config $CONFIG "${SET[@]}" --pool $pool ${EVAL_ARGS:-} $SH --controller $FIRST --blank_frames \
      ${prev:+--ckpt $prev} ${CALIB:+--calib $CALIB} --out $O${FIRST}__blank$SFX.jsonl
  [ "${REAL:-0}" = 1 ] && $PY -m cosar.eval.savr --config $CONFIG "${SET[@]}" --pool $pool ${EVAL_ARGS:-} $SH --controller $FIRST --clock real \
      ${prev:+--ckpt $prev} ${CALIB:+--calib $CALIB} --out $O${FIRST}__real$SFX.jsonl
  [ -n "$SUB" ] && continue
  for f in $RUN/eval/$pool/*.jsonl; do
    case $f in *__*.jsonl) continue ;; esac
    tag=$(basename $f .jsonl)
    M=""
    if [ "$tag" = "$FIRST" ] && [ -f $RUN/eval/$pool/${FIRST}__mute.jsonl ]; then M="--mute $RUN/eval/$pool/${FIRST}__mute.jsonl"; fi
    $PY -m cosar.eval.score $f $M --out $RUN/eval/$pool/${tag}_score.json
  done
done
if [ "${ANALYSIS:-0}" = 1 ]; then
  $PY -m cosar.eval.attention --config $CONFIG "${SET[@]}" --mode analysis --pool test ${prev:+--ckpt $prev} --out $RUN/attn/test.npz
  $PY -m cosar.eval.efficiency --config $CONFIG "${SET[@]}" --controller $FIRST ${prev:+--ckpt $prev} ${CALIB:+--calib $CALIB} --out $RUN/efficiency.json
fi
copy_home $NAME
echo "DONE $NAME"
