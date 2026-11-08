#!/usr/bin/env bash
# Sequential LLM chain with the sizes that fit the CPU budget (resumable: finished items are skipped).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { echo "[$(date +%H:%M:%S)] $*"; python -X utf8 scripts/run_llm.py "$@"; }
P=results/protorom/transformer_s0/predictions_test.jsonl
run --dataset protorom --task categorise --model qwen2.5:7b --preds $P --n 100 --prompt naive
run --dataset protorom --task categorise --model qwen2.5:7b --preds $P --n 100 --prompt diff
run --dataset protorom --task rerank --model qwen2.5:7b --preds $P --n 100
run --dataset wikihan --task reconstruct --model qwen2.5:7b --mode retrieval --k 8 --n 40
run --dataset wikihan --task rerank --model qwen2.5:7b --preds results/wikihan/transformer_s0/predictions_test.jsonl --n 40
echo "[$(date +%H:%M:%S)] chain3 done"
