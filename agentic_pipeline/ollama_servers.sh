#!/bin/bash
# Start Ollama servers pinned to GPU groups (shares the lab server with other jobs):
#   small  : GPU 0 -> :11434 (also the default for run_monthly.py)
#   small2 : GPU 2 -> :11435
#   agent  : GPU 1 -> :11437   (Navigator/Verifier for discovery, so it does not swap models with the sweep)
#   large  : GPUs 0,1 -> :11436   (only for >=70B models; started by the sweep when memory is free)
# OLLAMA_GPU_OVERHEAD reserves 4 GiB per GPU as headroom for other users' jobs.
OL=~/.local/ollama; mkdir -p $OL/logs
start() {  # name gpus port
  curl -s -m 2 127.0.0.1:$3/api/version >/dev/null && return   # already running
  env CUDA_VISIBLE_DEVICES=$2 OLLAMA_HOST=127.0.0.1:$3 OLLAMA_GPU_OVERHEAD=4294967296 \
      OLLAMA_KEEP_ALIVE=5m OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES= \
      setsid nohup $OL/bin/ollama serve > $OL/logs/server_$1.log 2>&1 < /dev/null &
}
case "${1:-small}" in
  small) start small 0 11434; start small2 2 11435 ;;
  large) start large 0,1 11436 ;;
  agent) start agent 1 11437 ;;
esac
