#!/bin/bash
set -euo pipefail

read -rp "Enter host port [8000]: " HOST_PORT
HOST_PORT="${HOST_PORT:-8000}"
if ! [[ "$HOST_PORT" =~ ^[0-9]+$ ]] || ((HOST_PORT < 1 || HOST_PORT > 65535)); then
  echo "Error: '$HOST_PORT' is not a valid port number (1-65535)." >&2
  exit 1
fi

API_KEY=""

read -rp "Configure API key? [y/N]: " CONFIGURE_API_KEY

case "${CONFIGURE_API_KEY,,}" in
y | yes)
  read -rsp "Enter API key (leave blank to auto-generate): " API_KEY
  echo

  if [[ -z "$API_KEY" ]]; then
    API_KEY="$(openssl rand -hex 32)"
    echo "Generated API key: $API_KEY"
    echo "Record this key somewhere secure."
  fi
  ;;
n | no | "") ;;
*)
  echo "Error: expected y or n, got '$CONFIGURE_API_KEY'." >&2
  exit 1
  ;;
esac

read -rp "Pull latest image? [y/N]: " PULL_IMAGE
case "${PULL_IMAGE,,}" in
y | yes)
  docker pull vllm/vllm-openai:cohere-asr-v2

  ;;
n | no | "")
  # skip pull, use whatever tag is already local
  ;;
*)
  echo "Error: expected y or n, got '$PULL_IMAGE'." >&2
  exit 1
  ;;
esac

docker run -d --gpus all \
  --ipc host \
  --shm-size=16g \
  -p "${HOST_PORT}:8000" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  vllm/vllm-openai:cohere-asr-v2 \
  ${API_KEY:+--api-key "$API_KEY"} \
  --model CohereLabs/cohere-transcribe-2.0-nano-vllm \
  --served-model-name cohere \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.05 \
  --kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}' \
  --compilation-config '{"custom_ops":["none","+rotary_embedding","+silu_and_mul"],"max_cudagraph_capture_size":16,"decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}'
