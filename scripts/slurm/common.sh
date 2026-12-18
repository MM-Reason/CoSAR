# Sourced by every sbatch script (submit from the repository root, or export REPO). Layout on the compute nodes:
#   $REPO                 copy of the repository (cosar/, bench/, coupling_estimation/, data/raw/), home is shared
#   $R/conda_envs/<env>   savr_hf451 (MiniCPM-o: transformers 4.51.3, peft 0.15.2), savrb (Qwen-Omni: transformers 5.x)
#   $R/checkpoints        backbone weights; $R/savr/videos_lowres EPIC proxies; $R/data/<benchmark> external sets
#   $R/cosar_runs         node-local run outputs (checkpoints stay here; predictions, scores and logs are copied home)
R=${R:?export R=<node-local fast disk with conda_envs, checkpoints, savr, data>}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CODE=$REPO
export HF_HOME=$R/.cache/huggingface TMPDIR=$R/tmp
export COSAR_REPO=$REPO COSAR_CKPT=$R/checkpoints COSAR_DATA_ROOT=$R/data COSAR_RUNS=${COSAR_RUNS:-$R/cosar_runs}
export COSAR_VIDEO_DIRS=${COSAR_VIDEO_DIRS:-$R/savr/videos_lowres} COSAR_RAW=$REPO/data/raw
export PYTHONPATH=$CODE
mkdir -p $TMPDIR $COSAR_RUNS $CODE/runs
cd $CODE
env_for() {
  case "$1" in
    *minicpmo45*) echo ${ENV:-savr_hf451} ;;
    *qwen*) echo ${ENV:-savrb} ;;
    *) echo ${ENV:-savrb} ;;
  esac
}
copy_home() {
  rsync -a --exclude 'ckpt/' --exclude 'step*/' "$COSAR_RUNS/$1/" "$CODE/runs/$1/"
}
