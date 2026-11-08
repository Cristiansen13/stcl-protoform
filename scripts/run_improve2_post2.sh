#!/usr/bin/env bash
# Re-rank the test-time-augmented beams of seeds 1 and 2 as soon as they exist, then compute the ensembles.
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8
log() { echo "[$(date +%H:%M:%S)] $*"; }
CRF=results/protorom_raw/classic/crf.pkl
for s in 1 2; do
  until [ -f results/protorom_raw/gru_all_s$s/metrics_tta.json ]; do sleep 60; done
  log "seed $s TTA ready: CRF re-ranking"
  python -X utf8 scripts/rerank_crf.py --dataset protorom --run results/protorom_raw/gru_all_s$s --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1 > results/logs/rerank_tta_crf_s$s.log 2>&1
  tail -n 1 results/logs/rerank_tta_crf_s$s.log
done
until [ -f results/protorom_raw/transformer_all_s0/rerank_crf.json ]; do sleep 60; done
log "computing final ensembles"
python -X utf8 scripts/ensemble2.py > results/logs/ensemble2.log 2>&1
cat results/logs/ensemble2.log
log "improve2 post done"
