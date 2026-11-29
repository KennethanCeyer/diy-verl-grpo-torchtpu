#!/usr/bin/env bash
# Bootstrap a Cloud TPU v6e VM with base CLI utilities and uv.
#
# Run ON the TPU VM:
#   bash scripts/setup_tpu_vm.sh [instance-name]

set -euo pipefail

INSTANCE_NAME="${1:-$(hostname)}"

echo ">>> [1/2] Installing base CLI utilities & uv on ${INSTANCE_NAME}..."
sudo apt-get update -y
sudo apt-get install -y curl git tmux jq ripgrep

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"

if ! grep -q 'export PATH="$HOME/.local/bin:$PATH"' "${HOME}/.bashrc"; then
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> "${HOME}/.bashrc"
fi

echo ">>> [2/2] Verification:"
uv --version
echo "Setup complete on ${INSTANCE_NAME}."
