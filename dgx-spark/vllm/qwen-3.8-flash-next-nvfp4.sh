#!/bin/bash
# pull latest image
docker pull vllm/vllm-openai:qwen38-flash-next

docker run -d -it --gpus all \
  --privileged --ipc=host -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:qwen38-flash-next nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --served-model-name qwen-3.8-flash-next \
  --no-enable-flashinfer-autotune \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --distributed-executor-backend mp \
  -cc.mode none \
  -cc.cudagraph_mode full_decode_only \
  --tensor-parallel-size 1 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
