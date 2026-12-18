#!/bin/bash
#SBATCH --job-name=cosar-prep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=runs/logs/prep-%j.out
# CPU preparation, no GPU: Stage 0 (K-hat, with the train-pool refit of the visual direction and the M sweep) and the
# CIGT training groups of the main runs and of the CIGT ablation, with query times from bench/step5_query_times.py.
# Writes into artifacts/ (home, shared by all nodes).
#   sbatch scripts/slurm/prep_cpu.sbatch       (WHAT="stage0 msweep cigt" by default)
set -eo pipefail
source ${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh
PY=$R/conda_envs/${ENV:-savrb}/bin/python
for w in ${WHAT:-stage0 msweep cigt}; do
  case $w in
    stage0) $PY -m cosar.train.stage0 --refit_visual --out artifacts/coupling/khat.npz ;;
    msweep) for M in 2 3 4 5 6; do $PY -m cosar.train.stage0 --M $M --out artifacts/coupling/khat_M$M.npz; done ;;
    cigt)
      gen() {
        local name=$1; shift
        $PY -m cosar.data.cigt_gen --pool train --out_dir artifacts/cigt/raw/$name "$@"
        $PY $REPO/bench/step5_query_times.py --in_dir artifacts/cigt/raw/$name --out_dir artifacts/cigt/$name
      }
      gen khat_c1 --variant khat --pad_extra 120 --cap 4
      gen khat_c0 --variant khat --pad_extra 0 --cap 4
      gen uniform_c0 --variant uniform --pad_extra 0 --cap 4
      gen khat_c1_cap16 --variant khat --pad_extra 120 --cap 16 ;;
  esac
done
echo DONE
