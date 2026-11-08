#!/usr/bin/env bash
# Post-processing of the third improvement round, run as soon as each training finishes:
#  * test-time augmentation + CRF + lexicon re-ranking of the copy GRU and of the continued GRU
#  * decoding ensembles that include the new models, then the final system ensembles
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 PROTOREC_THREADS=2 PYTHONIOENCODING=utf-8
log() { echo "[$(date +%H:%M:%S)] $*"; }
CRF=results/protorom_raw/classic/crf.pkl
LEX=data/latin_lexicon.json
MUS=0,0.5,1,2,4,6,8,12,16,32
R=results/protorom_raw
for run in gru_copy_s0 gru_all_cont_s0; do
  until [ -f $R/$run/metrics.json ]; do sleep 60; done
  log "$run ready: test-time augmentation + CRF/lexicon re-ranking"
  python -X utf8 scripts/tta_decode.py --run $R/$run --dataset protorom_raw --orders 5 --beam 5 > results/logs/tta_$run.log 2>&1
  python -X utf8 scripts/rerank_crf.py --dataset protorom --run $R/$run --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1,1.5 > results/logs/rerank_tta_crf_$run.log 2>&1
  python -X utf8 scripts/rerank_crf.py --dataset protorom --run $R/$run --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1,1.5 --mus $MUS --lexicon $LEX > results/logs/rerank_tta_lex_$run.log 2>&1
  tail -n 1 results/logs/rerank_tta_lex_$run.log
done
log "decoding ensemble of the continued seed 0 with seeds 1, 2 and the copy GRU (test-time augmented)"
python -X utf8 scripts/ensemble_decode.py --runs $R/gru_all_cont_s0,$R/gru_all_s1,$R/gru_all_s2,$R/gru_copy_s0 --out $R/gru_all_ens4 --dataset protorom_raw --orders 5 > results/logs/ensemble_decode_ens4_tta.log 2>&1
python -X utf8 scripts/rerank_crf.py --dataset protorom --run $R/gru_all_ens4 --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1,1.5 --mus $MUS --lexicon $LEX > results/logs/rerank_tta_lex_ens4.log 2>&1
tail -n 1 results/logs/rerank_tta_lex_ens4.log
log "final ensembles"
python -X utf8 scripts/ensemble3.py > results/logs/ensemble3.log 2>&1
cat results/logs/ensemble3.log
log "improve3 post done"
