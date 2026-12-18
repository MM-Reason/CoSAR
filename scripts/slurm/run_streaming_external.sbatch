#!/bin/bash
#SBATCH --job-name=savr-ext
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/logs/streamext-%j.out
# Usage: sbatch --export=ALL,BASELINE=videollm_online|dispider,REQ=<requests.jsonl>,OUT=<preds.jsonl>[,AUDIO=audio_caption|none] this.sbatch
R=${R:?export R=<node-local fast disk with conda_envs, checkpoints, savr, data>}
CODE=${CODE:-${SLURM_SUBMIT_DIR:-$PWD}}
export HF_HOME=$R/.cache/huggingface TMPDIR=$R/tmp
export PYTHONPATH=$CODE
cd $CODE
AUDIO=${AUDIO:-audio_caption}
CAPS=${CAPS:-${OUT%.jsonl}.captions.jsonl}
export PATH=$R/conda_envs/videollmonline/bin:$PATH
if [ "$AUDIO" = audio_caption ] && [ ! -s "$CAPS" ]; then
  $R/conda_envs/videollmonline/bin/python -m cosar.baselines.streaming_external.audio_captions --requests $REQ --out $CAPS
fi
case $BASELINE in
  videollm_online)
    $R/conda_envs/videollmonline/bin/python -m cosar.baselines.streaming_external.videollm_online \
      --requests $REQ --out $OUT --repo $R/repos/videollm-online --ckpt_dir $R/checkpoints/videollm-online-8b-v1plus \
      --llm $R/checkpoints/Meta-Llama-3-8B-Instruct --audio_mode $AUDIO --captions $CAPS ;;
  dispider)
    $R/conda_envs/dispider/bin/python -m cosar.baselines.streaming_external.dispider \
      --requests $REQ --out $OUT --repo $R/repos/Dispider --ckpt_dir $R/checkpoints/Dispider \
      --audio_mode $AUDIO --captions $CAPS ;;
  *) echo "BASELINE must be videollm_online or dispider"; exit 1 ;;
esac
