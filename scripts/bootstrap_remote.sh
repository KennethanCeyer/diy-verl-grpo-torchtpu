#!/usr/bin/env bash
# From your local Mac, bootstrap active TPU VMs with:
#   - Repo sync (~/diy-verl-grpo-torchtpu via SSH tar stream; works for private repos)
#   - Base CLI utilities (uv, tmux, git, jq)
#   - Local ~/.ssh/config entries for one-command SSH access
#
# Usage:
#   TPU_ZONE=europe-west4-a ./scripts/bootstrap_remote.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ZONE="${TPU_ZONE:-europe-west4-a}"
SSH_KEY="${HOME}/.ssh/google_compute_engine"
SSH_CONFIG="${HOME}/.ssh/config"

mkdir -p "${HOME}/.ssh"
chmod 700 "${HOME}/.ssh"
touch "${SSH_CONFIG}"
chmod 600 "${SSH_CONFIG}"

for NODE in diy-grpo-trainer diy-grpo-rollout; do
  STATE=$(gcloud compute tpus tpu-vm describe "${NODE}" --zone="${ZONE}" --format="value(state)" 2>/dev/null || echo "NOT_FOUND")
  if [[ "${STATE}" != "READY" ]]; then
    echo ">>> [${NODE}] state is ${STATE} (not READY yet). Skipping."
    continue
  fi

  EXT_IP=$(gcloud compute tpus tpu-vm describe "${NODE}" --zone="${ZONE}" --format="value(networkEndpoints[0].accessConfig.externalIp)")
  INT_IP=$(gcloud compute tpus tpu-vm describe "${NODE}" --zone="${ZONE}" --format="value(networkEndpoints[0].ipAddress)")
  echo ">>> [${NODE}] READY (ext=${EXT_IP}, int=${INT_IP})"

  echo ">>> Syncing repository to ${NODE}:~/diy-verl-grpo-torchtpu..."
  tar -C "${REPO_ROOT}" \
    --exclude='.git' \
    --exclude='specs' \
    --exclude='results/logs' \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='data/generated' \
    --exclude='assets/fonts' \
    -czf - . | \
    gcloud compute tpus tpu-vm ssh "${NODE}" --zone="${ZONE}" --quiet --command="
      mkdir -p ~/diy-verl-grpo-torchtpu && tar -xzf - -C ~/diy-verl-grpo-torchtpu
    "

  echo ">>> Bootstrapping base CLI utilities inside ${NODE}..."
  gcloud compute tpus tpu-vm ssh "${NODE}" --zone="${ZONE}" --quiet --command="
    bash ~/diy-verl-grpo-torchtpu/scripts/setup_tpu_vm.sh ${NODE}
  "

  REMOTE_USER=$(gcloud compute tpus tpu-vm ssh "${NODE}" --zone="${ZONE}" --quiet --command="whoami" | tr -d '\r\n')
  MARKER="# >>> ${NODE} (${ZONE}) >>>"
  END_MARKER="# <<< ${NODE} (${ZONE}) <<<"

  python3 - "${SSH_CONFIG}" "${MARKER}" "${END_MARKER}" <<'PY'
import sys, pathlib, re
path, start, end = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = path.read_text() if path.exists() else ""
pattern = re.compile(re.escape(start) + r".*?" + re.escape(end) + r"\n?", re.DOTALL)
path.write_text(pattern.sub("", text))
PY

  cat >> "${SSH_CONFIG}" <<EOF
${MARKER}
Host ${NODE}
  HostName ${EXT_IP}
  User ${REMOTE_USER}
  IdentityFile ${SSH_KEY}
  StrictHostKeyChecking accept-new
  ServerAliveInterval 60
  LocalForward 8265 localhost:8265
  LocalForward 6006 localhost:6006
${END_MARKER}
EOF
  echo ">>> Added SSH alias 'ssh ${NODE}' (${REMOTE_USER}@${EXT_IP}) to ~/.ssh/config"
done
