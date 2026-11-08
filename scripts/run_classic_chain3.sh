#!/usr/bin/env bash
# After the classic chain: CRF ensemble on the raw dictionary forms of full ProtoRom (for re-ranking the raw-form GRU).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
until grep -q "classic chain done" results/classic_chain2_log.txt 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] classic on protorom_raw"
python -X utf8 scripts/run_classic.py --dataset protorom_raw --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 5 --skip knn,logreg,copy,majority
echo "[$(date +%H:%M:%S)] classic chain3 done"
