#!/usr/bin/env bash
# Provision a 2-slice Cloud TPU v6e Flex-Start environment for VeRL GRPO on TorchTPU.
#
# Usage:
#   ./scripts/tpu_up.sh                 # Default: 2 x v6e-1 ($2.70/hr Flex-Start)
#   PRESET=scale-4b ./scripts/tpu_up.sh # 2 x v6e-4 ($10.80/hr Flex-Start)

set -euo pipefail

ZONE="${TPU_ZONE:-europe-west4-a}"
RUNTIME="${TPU_RUNTIME:-v2-alpha-tpuv6e}"
MAX_DURATION="${TPU_MAX_DURATION:-24h}"
PRESET="${PRESET:-smoke}"

case "${PRESET}" in
  smoke)
    ACCEL="v6e-1"
    ;;
  scale-4b)
    ACCEL="v6e-4"
    ;;
  scale-8b)
    ACCEL="v6e-8"
    ;;
  *)
    echo "Unknown PRESET=${PRESET}. Use smoke (v6e-1), scale-4b (v6e-4), or scale-8b (v6e-8)." >&2
    exit 1
    ;;
esac

for ROLE in trainer rollout; do
  QR_NAME="diy-grpo-${ROLE}-qr"
  NODE_ID="diy-grpo-${ROLE}"
  echo ">>> Requesting Flex-Start TPU: ${NODE_ID} (${ACCEL}) in ${ZONE} (max ${MAX_DURATION})..."
  gcloud alpha compute tpus queued-resources create "${QR_NAME}" \
    --zone="${ZONE}" \
    --node-id="${NODE_ID}" \
    --accelerator-type="${ACCEL}" \
    --runtime-version="${RUNTIME}" \
    --provisioning-model=flex-start \
    --max-run-duration="${MAX_DURATION}" \
    --quiet
done

echo ">>> Queued both slices. Run ./scripts/tpu_status.sh to monitor provisioning."
