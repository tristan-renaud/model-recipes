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
  docker pull vllm/vllm-openai:qwen4

  ;;
n | no | "")
  # skip pull, use whatever tag is already local
  ;;
*)
  echo "Error: expected y or n, got '$PULL_IMAGE'." >&2
  exit 1
  ;;
esac

docker run --gpus all \
  --privileged --ipc=host -p "${HOST_PORT}:8000" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  vllm/vllm-openai:qwen4 Qwen/Qwen4-35B-A3B-FP8 \
  ${API_KEY:+--api-key "$API_KEY"} \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --attention-config.indexer_kv_dtype fp8 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.75 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
