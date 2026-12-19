#!/bin/bash
set -euo pipefail

read -rp "Enter host port [8000]: " HOST_PORT
HOST_PORT="${HOST_PORT:-8000}"
if ! [[ "$HOST_PORT" =~ ^[0-9]+$ ]] || ((HOST_PORT < 1 || HOST_PORT > 65535)); then
  echo "Error: '$HOST_PORT' is not a valid port number (1-65535)." >&2
  exit 1
fi

read -rp "Pull latest image? [y/N]: " PULL_IMAGE
case "${PULL_IMAGE,,}" in
y | yes)
  docker pull vllm/vllm-openai:nightly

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
  --privileged --ipc=host -p "${HOST_PORT}:8000" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  vllm/vllm-openai:nightly mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral \
  --config-format mistral \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 524228 \
  --max-num-seqs 10 \
  --enable-auto-tool-choice \
  --tool-call-parser mistral \
  --reasoning-parser mistral \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
