#!/usr/bin/env bash
# After chain3: re-rank the candidates of the best ProtoRom model (GRU) as well.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
until grep -q "chain3 done" results/llm_chain3_log.txt 2>/dev/null; do sleep 60; done
run() { echo "[$(date +%H:%M:%S)] $*"; python -X utf8 scripts/run_llm.py "$@"; }
run --dataset protorom --task rerank --model qwen2.5:7b --preds results/protorom/gru_s0/predictions_test.jsonl --n 100
run --dataset protorom --task categorise --model qwen2.5:7b --preds results/protorom/gru_s0/predictions_test.jsonl --n 100 --prompt diff
echo "[$(date +%H:%M:%S)] chain4 done"
