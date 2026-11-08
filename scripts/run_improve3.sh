#!/usr/bin/env bash
# Third improvement round (ProtoRom, word forms + single-reflex rows + augmentation):
#  * pointer-generator GRU (copy mechanism over the source characters)
#  * continued training of the best augmented GRU (10 more epochs, lower learning rate)
# Post-processing (test-time augmentation, CRF + lexicon re-ranking, ensembles) is in run_improve3_post.sh.
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
G="--model gru --hidden 128 --layers 1 --dropout 0.2 --batch 32 --beam 5 --dataset protorom_raw --extra_train protorom_single_raw --augment 0.3 --ablate"
run() { out=$1; shift; mkdir -p $out; python -X utf8 -m protorec.train --out $out "$@" > results/logs/$(echo $out | sed 's#results/##; s#/#_#g').log 2>&1; }
OMP_NUM_THREADS=5 PROTOREC_THREADS=5 run results/protorom_raw/gru_copy_s0 $G --copy --seed 0 --epochs 20 --patience 5 --lr 0.002 &
OMP_NUM_THREADS=4 PROTOREC_THREADS=4 run results/protorom_raw/gru_all_cont_s0 $G --seed 3 --epochs 10 --patience 5 --lr 0.001 --warmup_epochs 1 --init results/protorom_raw/gru_all_s0/model.pt &
wait
echo "[$(date +%H:%M:%S)] improve batch 3 done"
