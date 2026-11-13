#!/bin/bash
# Classify a postings file with every model x mode in the evaluation design.
# Shares the lab GPUs with other jobs:
#   queue A -> Ollama on GPU 0 (:11434), queue B -> Ollama on GPU 2 (:11435): models <= 35B
#   queue L -> Ollama on GPUs 0+1 (:11436): >= 70B models; waits until queue A is done
#              AND both GPUs have >= 38 GiB free (i.e., other jobs have finished)
# Every run is resumable: re-running skips postings already predicted.
#
#   agentic_pipeline/run_model_sweep.sh data/gold_standard/2026-10-02/sample_full.jsonl
set -u
cd "$(dirname "$0")/.." || exit 1
POSTINGS="$1"
PY=.venv/bin/python
CL=agentic_pipeline/classify_postings.py
LOG=agentic_pipeline/runs/sweep_$(date +%Y%m%d_%H%M).log
mkdir -p agentic_pipeline/runs
agentic_pipeline/ollama_servers.sh small

run() {  # url model mode [repeat]
  OLLAMA_URL="$1" $PY $CL "$POSTINGS" --model "$2" --mode "$3" ${4:+--repeat $4} >> "$LOG" 2>&1
}
free_gib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }

A=http://127.0.0.1:11434; B=http://127.0.0.1:11435; L=http://127.0.0.1:11436

queueA() {  # primary system first, then its ablations, then panel members <= 35B
  run $A qwen3.6:35b-a3b full
  run $A qwen3.6:35b-a3b title_only
  run $A qwen3.6:27b full
  run $A gemma4:31b full
  run $A qwen3.6:35b-a3b full 1
  run $A qwen3.6:35b-a3b full 2
  run $A qwen3.6:35b-a3b full_think
  run $A olmo-3.1:32b-instruct full
}
queueB() {
  run $B mistral-small3.2:24b full
  run $B gpt-oss:20b full
  run $B qwen3.5:9b full
  run $B gemma4:12b full
  run $B phi4:14b full
  run $B llama3.1:8b full
  run $B olmo-3:7b-instruct full
  run $B gpt-oss:20b full_think
  run $B qwen3.5:9b full_think
}
queueL() {
  wait "$PID_A"
  until [ "$(free_gib 0)" -ge 38 ] && [ "$(free_gib 1)" -ge 38 ]; do
    echo "$(date) large queue waiting for GPU memory (GPU0 $(free_gib 0) GiB, GPU1 $(free_gib 1) GiB free)" >> "$LOG"
    sleep 600
  done
  agentic_pipeline/ollama_servers.sh large
  sleep 15
  run $L gpt-oss:120b full
  run $L llama3.3:70b full
  run $L gpt-oss:120b title_only
}

echo "sweep start $(date)" >> "$LOG"
queueA & PID_A=$!
queueB & PID_B=$!
queueL & PID_L=$!
wait $PID_A $PID_B $PID_L
echo "sweep done $(date)" >> "$LOG"
