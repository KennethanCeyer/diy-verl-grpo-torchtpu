#!/usr/bin/env bash
# Delete the Flex-Start TPU queued resources (and underlying VMs) to stop billing.

set -euo pipefail

ZONE="${TPU_ZONE:-europe-west4-a}"

for ROLE in trainer rollout; do
  QR_NAME="diy-grpo-${ROLE}-qr"
  echo ">>> Deleting queued resource ${QR_NAME} in ${ZONE}..."
  gcloud compute tpus queued-resources delete "${QR_NAME}" \
    --zone="${ZONE}" \
    --force \
    --quiet || true
done

echo ">>> Cleanup requested. Verify with ./scripts/tpu_status.sh"
