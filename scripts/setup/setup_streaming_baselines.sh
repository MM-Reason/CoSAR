#!/bin/bash
# Cluster-side setup of the external streaming baselines (VideoLLM-online, Dispider) and the Qwen2-Audio captioner.
# Run once by hand on a node with internet access (not through SLURM). Needs `hf auth login` for the gated Llama-3 weights.
set -euo pipefail
R=${R:?export R=<node-local fast disk with conda_envs, checkpoints, savr, data>}
export HF_HOME=$R/.cache/huggingface TMPDIR=$R/tmp
CONDA=${CONDA:-conda}
mkdir -p $R/repos $R/conda_envs $R/checkpoints $R/tmp

[ -d $R/repos/videollm-online ] || git clone https://github.com/showlab/videollm-online $R/repos/videollm-online
[ -d $R/repos/Dispider ] || git clone https://github.com/Mark12Ding/Dispider $R/repos/Dispider

# env 1: VideoLLM-online and the Qwen2-Audio captioner (README: torch 2.7.1+cu128, transformers 4.55.4)
E1=$R/conda_envs/videollmonline
if [ ! -x $E1/bin/python ]; then
  $CONDA create -y -p $E1 -c conda-forge python=3.10 ffmpeg
  $E1/bin/pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  $E1/bin/pip install transformers==4.55.4 accelerate deepspeed peft editdistance Levenshtein tensorboard gradio \
      moviepy submitit av soundfile huggingface_hub
fi

# env 2: Dispider (README: python 3.10, CUDA 12.1, torch 2.2.0, flash-attn 2.5.9.post1, transformers 4.41.2)
E2=$R/conda_envs/dispider
if [ ! -x $E2/bin/python ]; then
  $CONDA create -y -p $E2 -c conda-forge python=3.10 ffmpeg
  $E2/bin/pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
  $E2/bin/pip install flash-attn==2.5.9.post1 --no-build-isolation
  $E2/bin/pip install transformers==4.41.2 accelerate==0.27.2 decord huggingface_hub safetensors pillow numpy==1.26.4
fi

HF=$E1/bin/hf
$HF download chenjoya/videollm-online-8b-v1plus --local-dir $R/checkpoints/videollm-online-8b-v1plus
$HF download meta-llama/Meta-Llama-3-8B-Instruct --local-dir $R/checkpoints/Meta-Llama-3-8B-Instruct
$HF download Mar2Ding/Dispider --local-dir $R/checkpoints/Dispider
$HF download Qwen/Qwen2-Audio-7B-Instruct --local-dir $R/checkpoints/Qwen2-Audio-7B-Instruct
echo done
