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
  docker pull vllm/vllm-openai:nightly-aarch64

  ;;
n | no | "")
  # skip pull, use whatever tag is already local
  ;;
*)
  echo "Error: expected y or n, got '$PULL_IMAGE'." >&2
  exit 1
  ;;
esac

# runs model in docker
docker run -d --gpus all -p "${HOST_PORT}:8000" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:nightly-aarch64 \
  nvidia/Qwen3.6-35B-A3B-NVFP4 \
  ${API_KEY:+--api-key "$API_KEY"} \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --attention-backend flashinfer \
  --moe-backend marlin \
  --gpu-memory-utilization 0.4 \
  --max-model-len 262144 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --async-scheduling \
  --enable-prefix-caching \
  --load-format fastsafetensors \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_xml \
  --enable-auto-tool-choice
