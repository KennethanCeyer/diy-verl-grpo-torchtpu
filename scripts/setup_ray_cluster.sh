#!/usr/bin/env bash
# Launch a lightweight 2-VM Ray cluster across Flex-Start TPU VMs (no GKE required).
#
# Run on diy-grpo-trainer (Head + Trainer slice):
#   ROLE=head TPU_CHIPS=1 ./scripts/setup_ray_cluster.sh
#
# Run on diy-grpo-rollout (Worker + Rollout slice):
#   ROLE=worker HEAD_IP=<trainer-internal-ip> TPU_CHIPS=1 ./scripts/setup_ray_cluster.sh

set -euo pipefail

ROLE="${ROLE:-head}"
TPU_CHIPS="${TPU_CHIPS:-1}"
RAY_PORT="${RAY_PORT:-6379}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8265}"

# Prevent systemd-logind (RemoveIPC=yes) from wiping /dev/shm/torch_tpu_cache after SSH logout
sudo loginctl enable-linger "$(whoami)" 2>/dev/null || true
mkdir -p /dev/shm/torch_tpu_cache

source "${HOME}/venvs/torchtpu/bin/activate"
export PYTHONPATH="${HOME}/src/torchtitan:${HOME}/diy-verl-grpo-torchtpu:${PYTHONPATH:-}"
export VERL_PLATFORM=tpu
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin,plugins.gemma3_torchtitan_tpu
export RAY_memory_monitor_refresh_ms=0
export RAY_memory_usage_threshold=0.99

if [[ "${ROLE}" == "head" ]]; then
  ray stop --force || true
  ray start --head \
    --port="${RAY_PORT}" \
    --dashboard-host=0.0.0.0 \
    --dashboard-port="${DASHBOARD_PORT}" \
    --resources="{\"TPU\": ${TPU_CHIPS}, \"tpu-group-0\": 1}"
  echo ">>> Ray head started (tpu-group-0, TPU=${TPU_CHIPS}). Dashboard on port ${DASHBOARD_PORT}."
elif [[ "${ROLE}" == "worker" ]]; then
  : "${HEAD_IP:?Set HEAD_IP to the internal VPC IP of diy-grpo-trainer}"
  ray stop --force || true
  ray start \
    --address="${HEAD_IP}:${RAY_PORT}" \
    --resources="{\"TPU\": ${TPU_CHIPS}, \"tpu-group-1\": 1}"
  echo ">>> Ray worker connected to ${HEAD_IP}:${RAY_PORT} (tpu-group-1, TPU=${TPU_CHIPS})."
else
  echo "Invalid ROLE=${ROLE}. Expected head or worker." >&2
  exit 1
fi
