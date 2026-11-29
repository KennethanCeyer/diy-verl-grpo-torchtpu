#!/usr/bin/env bash
# Show Flex-Start queued resources and active TPU VM IPs.

set -euo pipefail

ZONE="${TPU_ZONE:-europe-west4-a}"

echo "=== Queued Resources (${ZONE}) ==="
gcloud compute tpus queued-resources list \
  --zone="${ZONE}" \
  --format="table(name.basename(),tpu.nodeSpec[0].node.acceleratorType,state.state,createTime)"

echo ""
echo "=== TPU VMs (${ZONE}) ==="
gcloud compute tpus tpu-vm list \
  --zone="${ZONE}" \
  --format="table(name.basename(),acceleratorType,state,networkEndpoints[0].ipAddress,networkEndpoints[0].accessConfig.externalIp)"
