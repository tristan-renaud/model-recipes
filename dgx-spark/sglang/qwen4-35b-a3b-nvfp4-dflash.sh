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
  docker pull lmsysorg/sglang:qwen4

  ;;
n | no | "")
  # skip pull, use whatever tag is already local
  ;;
*)
  echo "Error: expected y or n, got '$PULL_IMAGE'." >&2
  exit 1
  ;;
esac

docker run -d --gpus all --ipc host -p "${HOST_PORT}:30000" \
  -v ~/cache/sglang:/root/.cache/sglang \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=${HF_TOKEN:-}" \
  lmsysorg/sglang:qwen4 sglang serve \
  ${API_KEY:+--api-key "$API_KEY"} \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --no-ple-offload-embedding \
  --mem-fraction-static 0.90 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --trust-remote-code \
  --tp 1 \
  --host 0.0.0.0 \
  --port 30000
