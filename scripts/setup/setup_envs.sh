#!/bin/bash
# Run on one compute node, then rsync $R/conda_envs/<env> to the other nodes.
# Adds the few packages CoSAR needs to the two existing backbone envs (nothing is installed into base):
#   savr_hf451  MiniCPM-o 4.5 (transformers 4.51.3, peft 0.15.2)
#   savrb       Qwen2.5-Omni / Qwen3-Omni (transformers 5.x; vLLM is not used by CoSAR)
# and checks that the stub test suite passes in each.
set -eo pipefail
R=${R:?export R=<node-local fast disk with conda_envs, checkpoints, savr, data>}
CONDA=${CONDA:-conda}
CODE=${CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
for env in savr_hf451 savrb; do
  PY=$R/conda_envs/$env/bin/python
  $PY -m pip install --no-deps "peft>=0.15.2" pyyaml scikit-learn soundfile pytest 2>&1 | tail -2
  $PY -c "import torch, transformers, peft, yaml; print('$env', torch.__version__, transformers.__version__, peft.__version__)"
  (cd $CODE && $PY -m pytest -q tests -x -k "not smoke" | tail -2)
done
# CPU-only environment for the tests and the analysis scripts:
#   conda create -n cosar python=3.11 numpy scipy pandas pyyaml pytorch pysoundfile \
#     matplotlib scikit-learn pytest
