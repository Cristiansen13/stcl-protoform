#!/usr/bin/env bash
# Post-processing of the second improvement round, run as soon as each training finishes:
#  * reflex-prediction (+CRF) re-ranking of the augmented GRU's test-time-augmented beams
#  * test-time augmentation + CRF re-ranking of the extra seeds, then seed / system ensembles
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=3 PROTOREC_THREADS=3 PYTHONIOENCODING=utf-8
log() { echo "[$(date +%H:%M:%S)] $*"; }
CRF=results/protorom_raw/classic/crf.pkl
until [ -f results/protorom_raw/p2d_gru_s0/metrics.json ]; do sleep 60; done
log "p2d model ready: re-ranking the TTA beams with reflex prediction + CRF"
python -X utf8 scripts/rerank_p2d.py --dataset protorom_raw --run results/protorom_raw/gru_all_s0 --p2d results/protorom_raw/p2d_gru_s0 --crf $CRF --suffix _tta --n_cands 10 > results/logs/rerank_p2d_tta.log 2>&1
tail -n 5 results/logs/rerank_p2d_tta.log
for s in 1 2; do
  until [ -f results/protorom_raw/gru_all_s$s/metrics.json ]; do sleep 60; done
  log "seed $s ready: test-time augmentation + CRF re-ranking"
  python -X utf8 scripts/tta_decode.py --run results/protorom_raw/gru_all_s$s --dataset protorom_raw --orders 5 --beam 5 > results/logs/tta_gru_all_s$s.log 2>&1
  python -X utf8 scripts/rerank_crf.py --dataset protorom --run results/protorom_raw/gru_all_s$s --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1 > results/logs/rerank_tta_crf_s$s.log 2>&1
  tail -n 1 results/logs/rerank_tta_crf_s$s.log
done
until [ -f results/protorom_raw/transformer_all_s0/metrics.json ]; do sleep 60; done
log "augmented transformer ready: CRF re-ranking"
python -X utf8 scripts/rerank_crf.py --dataset protorom --run results/protorom_raw/transformer_all_s0 --crf $CRF --lams 0.3,0.5,0.7,1,1.5 > results/logs/rerank_transformer_all.log 2>&1
tail -n 1 results/logs/rerank_transformer_all.log
log "computing final ensembles"
python -X utf8 scripts/ensemble2.py > results/logs/ensemble2.log 2>&1
cat results/logs/ensemble2.log
log "improve2 post done"
