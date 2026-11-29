#!/usr/bin/env bash
# Install the TorchTPU 0.2.0 + VeRL + verl-hardware-plugin + TorchTitan + vLLM-TorchTPU
# stack inside a Python 3.12 virtual environment on a Cloud TPU v6e VM.
#
# Versions are pinned to match verl/examples/tpu/grpo/Dockerfile (2026-11).

set -xeuo pipefail

VENV_DIR="${HOME}/venvs/torchtpu"
WORK_DIR="${HOME}/src"
mkdir -p "${HOME}/venvs" "${WORK_DIR}"

export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# System build dependencies
sudo apt-get update -y
sudo apt-get install -y build-essential cmake ninja-build \
  libgoogle-perftools4 libopenblas-base libopenmpi-dev libomp-dev git curl

# Create Python 3.12 virtualenv via uv (idempotent)
if [[ ! -d "${VENV_DIR}" ]]; then
  uv python install 3.12
  uv venv --python 3.12 "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"

LIBTPU_LINKS="https://storage.googleapis.com/jax-releases/libtpu_releases.html"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"

TORCH_VER="2.13.0"
TORCHVISION_VER="0.28.0"
JAX_VER="0.12.0.1"
LIBTPU_VER="0.0.50"
TORCH_TPU_VER="0.2.0"
TPU_SYNC_VER="0.0.1.dev20261103081657"

TORCHTITAN_COMMIT="109bd61829a97f647e4d0d623e77e0a518151ac2"
VLLM_TORCHTPU_COMMIT="281b52666c6a4f1e64e97ad573a66d1082d178c3"
VERL_PLUGIN_COMMIT="0bc8bbac944e753686f89718c0c5eac61e84b912"

uv pip install --upgrade pip setuptools wheel
uv pip install "ray[default]>=2.56.0" pandas==2.3.3 sacrebleu pytest datasets pyarrow huggingface_hub

# 1. JAX / libtpu / PyTorch CPU + TorchTPU 0.2.0 + tpu-sync
pip install "jax[tpu]==${JAX_VER}" -f "${LIBTPU_LINKS}"
pip install tokamax==0.0.17
pip install "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" --index-url "${TORCH_INDEX}"
pip install "libtpu==${LIBTPU_VER}" -f "${LIBTPU_LINKS}"
pip install --pre --no-deps "torch-tpu==${TORCH_TPU_VER}" "tpu-sync-torch==${TPU_SYNC_VER}"
pip install typeguard==2.13.3
pip install portpicker absl-py numpy gcsfs frozendict fairscale "tyro>=1.0.5" torchao==0.17.0

# 2. TorchTitan
if [[ ! -d "${WORK_DIR}/torchtitan" ]]; then
  git clone https://github.com/google-pytorch/torchtitan.git "${WORK_DIR}/torchtitan"
fi
git -C "${WORK_DIR}/torchtitan" checkout "${TORCHTITAN_COMMIT}"
pip install -r "${WORK_DIR}/torchtitan/requirements.txt"

# 3. vLLM + vllm-torchtpu
if [[ ! -d "${WORK_DIR}/vllm" ]]; then
  git clone --branch v0.32.0 --depth 1 https://github.com/vllm-project/vllm.git "${WORK_DIR}/vllm"
fi
sed -i '/tpu-inference/d' "${WORK_DIR}/vllm/requirements/tpu.txt"

if [[ ! -d "${WORK_DIR}/vllm-torchtpu" ]]; then
  git clone https://github.com/vllm-project/vllm-torchtpu.git "${WORK_DIR}/vllm-torchtpu"
fi
git -C "${WORK_DIR}/vllm-torchtpu" checkout "${VLLM_TORCHTPU_COMMIT}"

pip install cmake ninja setuptools-scm setuptools-rust "pyzmq>=27"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0 VLLM_TARGET_DEVICE=empty \
  pip install --no-build-isolation -e "${WORK_DIR}/vllm"
pip install tpu-info pathwaysutils numba==0.65.0 "transformers>=5.18.0,<5.20.0" "fastapi<0.137" "sentencepiece<0.2.2"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_TORCHTPU_CORE=0.0.0 \
  pip install --no-build-isolation --pre --no-deps -e "${WORK_DIR}/vllm-torchtpu"

# 4. VeRL + verl-hardware-plugin
if [[ ! -d "${WORK_DIR}/verl" ]]; then
  git clone https://github.com/verl-project/verl.git "${WORK_DIR}/verl"
fi
if [[ ! -d "${WORK_DIR}/verl-hardware-plugin" ]]; then
  git clone https://github.com/verl-project/verl-hardware-plugin.git "${WORK_DIR}/verl-hardware-plugin"
fi
git -C "${WORK_DIR}/verl-hardware-plugin" checkout "${VERL_PLUGIN_COMMIT}"

pip install accelerate codetiming dill hydra-core peft pybind11 pylatexenc \
  "tensordict==0.15.1" orjson torchdata wandb "packaging>=20.0" uvicorn \
  tensorboard TransferQueue==0.1.11
pip install --no-deps -e "${WORK_DIR}/verl"
pip install --no-deps -e "${WORK_DIR}/verl-hardware-plugin"
pip install --no-deps -e "${HOME}/diy-verl-grpo-torchtpu"

# 5. Re-pin TorchTPU + CPU torch last so transitive deps never clobber them
pip install --no-deps "torch==${TORCH_VER}+cpu" "torchvision==${TORCHVISION_VER}+cpu" --index-url "${TORCH_INDEX}"
pip install --pre --no-deps "torch-tpu==${TORCH_TPU_VER}" "tpu-sync-torch==${TPU_SYNC_VER}"
pip install --no-deps "jax==${JAX_VER}" "jaxlib==${JAX_VER}" "libtpu==${LIBTPU_VER}" numba==0.65.0 \
  "transformers>=5.18.0,<5.20.0" "fastapi<0.137" -f "${LIBTPU_LINKS}"

# Smoke verify
PYTHONPATH="${WORK_DIR}/torchtitan" VERL_PLATFORM=tpu VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin \
  python3 -c '
import torch, torch_tpu
print("TPU available:", torch.accelerator.is_available(), "count:", torch.accelerator.device_count())
from verl.plugin.platform.platform_manager import get_platform
p = get_platform()
print("VeRL platform:", p.device_name, p.vendor_name, p.communication_backend_name())
'
