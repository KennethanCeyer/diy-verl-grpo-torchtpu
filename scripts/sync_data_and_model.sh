#!/usr/bin/env bash
# Download Qwen3-0.6B locally and build CoEdIT + seed Parquet datasets on a TPU VM.
# Run inside ~/venvs/torchtpu on BOTH diy-grpo-trainer and diy-grpo-rollout.

set -xeuo pipefail

source "${HOME}/venvs/torchtpu/bin/activate"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-0.6B}"
MODEL_DIR="${MODEL_DIR:-${HOME}/models/Qwen3-0.6B}"
REPO_DIR="${HOME}/diy-verl-grpo-torchtpu"

mkdir -p "${HOME}/models"
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL_ID}', local_dir='${MODEL_DIR}')
print('Downloaded ${MODEL_ID} -> ${MODEL_DIR}')
"

cd "${REPO_DIR}"
python3 data/prepare_writing_dataset.py --mode seed --output-dir data/generated/writing_seed
python3 data/prepare_writing_dataset.py --mode coedit --max-train 4000 --max-val 256 --output-dir data/generated/coedit
