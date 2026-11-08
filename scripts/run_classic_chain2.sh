#!/usr/bin/env bash
# Classical systems on the remaining datasets, with per-language CRF training in parallel processes.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { echo "[$(date +%H:%M:%S)] classic $*"; python -X utf8 scripts/run_classic.py "$@"; }
run --dataset protorom --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 5
run --dataset protorom_all5_raw --window 2 --c1 0.1 --c2 0.1 --max_iter 80 --workers 5 --skip knn
run --dataset protorom_all5_nodia --window 2 --c1 0.1 --c2 0.1 --max_iter 80 --workers 5 --skip knn
run --dataset wikihan --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 4
run --dataset romphon --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 5
run --dataset romorth --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 5
echo "[$(date +%H:%M:%S)] classic chain done"
