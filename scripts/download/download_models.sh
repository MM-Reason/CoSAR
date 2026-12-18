#!/bin/bash
# Downloads the three backbones into $R/checkpoints on a node with internet access (prepare
# without holding a GPU), then rsync them to the training nodes. Folder names match configs/make_configs.py (ckpt).
set -eo pipefail
R=${R:?export R=<node-local fast disk with conda_envs, checkpoints, savr, data>}
export HF_HOME=$R/.cache/huggingface
HF=${HF:-$R/conda_envs/savrb/bin/huggingface-cli}
for repo in openbmb/MiniCPM-o-4_5 Qwen/Qwen2.5-Omni-7B Qwen/Qwen3-Omni-30B-A3B-Instruct; do
  name=$(basename $repo)
  [ -d $R/checkpoints/$name ] && { echo "have $name"; continue; }
  $HF download $repo --local-dir $R/checkpoints/$name
done
