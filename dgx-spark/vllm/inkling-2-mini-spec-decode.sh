#!/bin/bash
# pull latest image
docker pull vllm/vllm-openai:inkling-2-mini

docker run -d -it --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:inkling-2-mini \
  thinkingmachines/Inkling-2-Mini \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name inkling-2-mini \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.5 \
  --max-model-len 262144 \
  --max-num-seqs 8 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
