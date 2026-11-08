#!/usr/bin/env bash
# Resume the lower-priority jobs that were paused during the ProtoRom improvement study.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONPATH=src
log() { echo "[$(date +%H:%M:%S)] $*"; }
# 1. classical systems on the remaining datasets (parallel per-language CRFs)
for ds in wikihan romphon romorth; do
  if [ ! -f results/$ds/classic/metrics.json ]; then
    log "classic on $ds"; python -X utf8 scripts/run_classic.py --dataset $ds --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 4
  fi
done
# 2. CRF ensemble on raw ProtoRom forms (for re-ranking the raw-form GRU)
if [ ! -f results/protorom_raw/classic/metrics.json ]; then
  log "classic on protorom_raw"; python -X utf8 scripts/run_classic.py --dataset protorom_raw --window 2 --c1 0.1 --c2 0.1 --max_iter 60 --min_label_freq 3 --workers 5 --skip knn,logreg,copy,majority
fi
# 3. remaining neural jobs (Hóu, WikiHan GRU + PanPhon)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PROTOREC_THREADS=4
T="--d_model 128 --layers 2 --ff 256 --dropout 0.1 --lr 0.002 --label_smoothing 0.0"
G="--hidden 128 --layers 1 --dropout 0.2 --lr 0.002 --batch 64"
[ -f results/hou/transformer_s0/metrics.json ] || python -X utf8 -m protorec.train --dataset hou --model transformer --seed 0 --epochs 150 --patience 25 $T --batch 16 --out results/hou/transformer_s0 > results/logs/hou_transformer_s0.log 2>&1 &
[ -f results/wikihan/gru_phon_s0/metrics.json ] || python -X utf8 -m protorec.train --dataset wikihan --model gru --seed 0 --epochs 40 --patience 8 $G --phon --out results/wikihan/gru_phon_s0 > results/logs/wikihan_gru_phon_s0.log 2>&1 &
wait
# 4. LLM: re-rank and annotate the GRU's output
run() { log "$*"; python -X utf8 scripts/run_llm.py "$@"; }
run --dataset protorom --task rerank --model qwen2.5:7b --preds results/protorom/gru_s0/predictions_test.jsonl --n 100
run --dataset protorom --task categorise --model qwen2.5:7b --preds results/protorom/gru_s0/predictions_test.jsonl --n 100 --prompt diff
log "resume done"
