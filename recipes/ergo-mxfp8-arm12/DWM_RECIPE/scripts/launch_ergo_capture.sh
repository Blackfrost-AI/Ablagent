#!/usr/bin/env bash
# Amazon-FMR/Ergo-mxfp8 S2 capture launcher (TP8+EP8, SP=OFF, enforce_eager=True)
set -euo pipefail

IMAGE_REF="vllm/vllm-openai:amazon-fmr-ergo"
EXPECTED_IMAGE_ID="sha256:a1e9cea03633"

ACTUAL_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE_REF")"
if [[ "$ACTUAL_ID" != "${EXPECTED_IMAGE_ID}"* ]]; then
  echo "FATAL image id mismatch: got $ACTUAL_ID expected prefix $EXPECTED_IMAGE_ID" >&2
  exit 2
fi

USED_MB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')"
if (( USED_MB > 100 )); then
  echo "FATAL GPUs not free before capture launch (total used=${USED_MB} MiB)" >&2
  exit 3
fi

exec docker run --rm --name ergo-s2-capture --gpus all --ipc=host --network=host \
  --privileged \
  -v /:/host \
  -e ERGO_CAPTURE_OUT=/host/root/ergo-s0/s2-capture \
  -e VLLM_PLUGINS=ergo_s2_plugin \
  -e VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint bash \
  "$IMAGE_REF" -c "
pip install --no-deps --no-build-isolation -q /host/root/ergo-s0/plugin_pkg && \
exec python3 /host/root/ergo-s0/scripts/ergo_s2_driver.py
"
