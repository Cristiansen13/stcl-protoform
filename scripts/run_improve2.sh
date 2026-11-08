#!/usr/bin/env bash
# Second improvement round: reflex-prediction model, seed ensemble of the augmented GRU, augmented Transformer.
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PROTOREC_THREADS=3 PYTHONIOENCODING=utf-8
G="--model gru --hidden 128 --layers 1 --dropout 0.2 --lr 0.002"
T="--model transformer --d_model 128 --layers 2 --ff 256 --dropout 0.1 --lr 0.002 --label_smoothing 0.0"
run() { out=$1; shift; mkdir -p $out; python -X utf8 -m protorec.train --out $out "$@" > results/logs/$(echo $out | sed 's#results/##; s#/#_#g').log 2>&1; }
# reflex prediction (proto -> daughter) on raw forms + single-reflex rows
run results/protorom_raw/p2d_gru_s0 --dataset protorom_raw --extra_train protorom_single_raw --task reflex --seed 0 --epochs 12 --patience 4 --batch 128 --beam 1 $G &
# two more seeds of the best configuration (augmented GRU)
run results/protorom_raw/gru_all_s1 --dataset protorom_raw --extra_train protorom_single_raw --augment 0.3 --seed 1 --epochs 20 --patience 5 --batch 32 $G &
run results/protorom_raw/gru_all_s2 --dataset protorom_raw --extra_train protorom_single_raw --augment 0.3 --seed 2 --epochs 20 --patience 5 --batch 32 $G &
# augmented Transformer on raw forms
run results/protorom_raw/transformer_all_s0 --dataset protorom_raw --extra_train protorom_single_raw --augment 0.3 --seed 0 --epochs 20 --patience 5 --batch 64 $T &
wait
echo "[$(date +%H:%M:%S)] improve batch 2 done"
