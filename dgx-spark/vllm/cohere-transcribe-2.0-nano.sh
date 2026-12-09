#!/bin/bash
docker pull vllm/vllm-openai:cohere-asr-v2

docker run -d --gpus all \
  --ipc host \
  --shm-size=16g \
  -p 8010:8010 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  vllm/vllm-openai:cohere-asr-v2 \
  --model CohereLabs/cohere-transcribe-2.0-nano-vllm \
  --served-model-name cohere \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8010 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.05 \
  --kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}' \
  --compilation-config '{"custom_ops":["none","+rotary_embedding","+silu_and_mul"],"max_cudagraph_capture_size":16,"decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}'
