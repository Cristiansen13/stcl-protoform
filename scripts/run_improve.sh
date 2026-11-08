#!/usr/bin/env bash
# Controlled GRU variants on ProtoRom (batch 32, 20 epochs): baseline / raw forms / +single-reflex data / all+augmentation
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PROTOREC_THREADS=3 PYTHONIOENCODING=utf-8
COMMON="--model gru --seed 0 --epochs 20 --patience 5 --hidden 128 --layers 1 --dropout 0.2 --lr 0.002 --batch 32 --beam 5"
run() { out=$1; shift; mkdir -p $out; echo lock > $out/RUNNING; python -X utf8 -m protorec.train $COMMON --out $out "$@" > results/logs/$(echo $out | sed 's#results/##; s#/#_#g').log 2>&1; rm -f $out/RUNNING; }
run results/protorom/gru_b32_s0 --dataset protorom &
run results/protorom_raw/gru_b32_s0 --dataset protorom_raw &
run results/protorom/gru_single_s0 --dataset protorom --extra_train protorom_single &
run results/protorom_raw/gru_all_s0 --dataset protorom_raw --extra_train protorom_single_raw --augment 0.3 --ablate &
wait
echo "[$(date +%H:%M:%S)] improve batch 1 done"
