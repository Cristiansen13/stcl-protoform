#!/usr/bin/env bash
# Sequential chain of LLM experiments (Ollama serves one request at a time).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { echo "[$(date +%H:%M:%S)] $*"; python -X utf8 scripts/run_llm.py "$@"; }
run --dataset protorom --task reconstruct --model qwen2.5:7b --mode retrieval --k 8 --n 150
run --dataset protorom --task reconstruct --model qwen2.5:7b --mode zero --n 150
run --dataset protorom --task reconstruct --model qwen2.5:1.5b --mode retrieval --k 8 --n 150
run --dataset protorom --task reconstruct --model qwen2.5:7b --mode random --k 8 --n 150
run --dataset wikihan --task reconstruct --model qwen2.5:7b --mode retrieval --k 8 --n 80
run --dataset wikihan --task reconstruct --model qwen2.5:7b --mode zero --n 80
echo "[$(date +%H:%M:%S)] chain done"
