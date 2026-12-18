#!/bin/bash
#SBATCH --job-name=reason
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/reason-%j.out
# Explicit reasoning with and without CPA (Appendix results): evaluation at the oracle answer time, where the model
# first reasons for at most BUDGET tokens and then answers; the direct answer of the same step is kept in each row.
#   sbatch --nodelist=<node> --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml reason.sbatch
#   CONFIG=configs/main/minicpmo45_zeroshot.yaml (no checkpoint); CONFIG=configs/ablations/factorial/cigt1_cpa0_cha0.yaml
# Optional: EVAL_FROM=<name> (checkpoint of another run), POOLS (default "test_sub test_natural"), BUDGET (256),
# SUB (default "--gshard 0 --ngshards 2" on test_sub; the natural pool is always complete), NSHARDS/SHARD (rows),
# LIMIT=20 (smoke test: the first 20 rows per pool).
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
NAME=$(basename $CONFIG .yaml)
PY=$R/conda_envs/$(env_for $CONFIG)/bin/python
SRC=$COSAR_RUNS/${EVAL_FROM:-$NAME}/stage3
CK=""
[ -d $SRC/ckpt ] && CK="--ckpt $SRC/ckpt"
B=${BUDGET:-256}
for pool in ${POOLS:-test_sub test_natural}; do
  S=""
  [ "$pool" = test_sub ] && S=${SUB:---gshard 0 --ngshards 2}
  OUT=$COSAR_RUNS/$NAME/eval/$pool/oracle_reason$B${NSHARDS:+_s${SHARD:-0}of$NSHARDS}.jsonl
  $PY -m cosar.eval.savr --config $CONFIG --set data.bench_out=bench/out/v3_full ${EXTRA:-} --pool $pool $S $CK \
    --controller oracle --reason $B --shard ${SHARD:-0} --nshards ${NSHARDS:-1} --limit ${LIMIT:-0} --out $OUT
done
echo "DONE reason $NAME"
