#!/bin/bash
docker run -d --gpus all --ipc host --shm-size=16g -p 8000:8000 \
  -v ~/models:/models:ro \
  -v ~/cache/sglang:/root/.cache/sglang \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=<your-hf-token>" \
  lmsysorg/sglang:qwen4 sglang serve \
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
  --port 8000
