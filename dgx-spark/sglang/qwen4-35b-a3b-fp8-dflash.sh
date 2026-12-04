#!/bin/bash
docker pull lmsysorg/sglang:qwen4

docker run -d --gpus all \
  --shm-size 32g \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=<your-hf-token>" \
  --ipc=host \
  lmsysorg/sglang:qwen4 \
  sglang serve \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --tp 1 \
  --mem-fraction-static 0.65 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --host 0.0.0.0 \
  --port 8000
