#!/usr/bin/env bash
# Second LLM chain: re-ranking and error annotation need the trained Transformer predictions.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
while [ ! -f results/protorom/transformer_s0/predictions_test.jsonl ]; do sleep 60; done
run() { echo "[$(date +%H:%M:%S)] $*"; python -X utf8 scripts/run_llm.py "$@"; }
run --dataset protorom --task categorise --model qwen2.5:7b --preds results/protorom/transformer_s0/predictions_test.jsonl --n 200
run --dataset protorom --task rerank --model qwen2.5:7b --preds results/protorom/transformer_s0/predictions_test.jsonl --n 150
while [ ! -f results/wikihan/transformer_s0/predictions_test.jsonl ]; do sleep 60; done
run --dataset wikihan --task rerank --model qwen2.5:7b --preds results/wikihan/transformer_s0/predictions_test.jsonl --n 80
echo "[$(date +%H:%M:%S)] chain2 done"
