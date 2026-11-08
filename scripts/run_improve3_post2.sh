#!/usr/bin/env bash
# Lean post-processing of round 3 (the continued GRU was processed separately): copy GRU -> TTA + CRF/lexicon
# re-ranking; 4-model decoding ensemble (continued seed 0, seeds 1, 2, copy GRU) + re-ranking; final ensembles.
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=3 PROTOREC_THREADS=3 PYTHONIOENCODING=utf-8
log() { echo "[$(date +%H:%M:%S)] $*"; }
CRF=results/protorom_raw/classic/crf.pkl
LEX=data/latin_lexicon.json
MUS=0,0.5,1,2,4,6,8,12,16,32
R=results/protorom_raw
until [ -f $R/gru_copy_s0/metrics.json ]; do sleep 30; done
log "copy GRU ready: test-time augmentation + CRF/lexicon re-ranking"
python -X utf8 scripts/tta_decode.py --run $R/gru_copy_s0 --dataset protorom_raw --orders 5 --beam 5 > results/logs/tta_gru_copy_s0.log 2>&1
python -X utf8 scripts/rerank_crf.py --dataset protorom --run $R/gru_copy_s0 --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1,1.5 > results/logs/rerank_tta_crf_gru_copy_s0.log 2>&1
python -X utf8 scripts/rerank_crf.py --dataset protorom --run $R/gru_copy_s0 --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1,1.5 --mus $MUS --lexicon $LEX > results/logs/rerank_tta_lex_gru_copy_s0.log 2>&1
grep -h TEST results/logs/rerank_tta_lex_gru_copy_s0.log
log "4-model decoding ensemble (continued seed 0, seeds 1, 2, copy GRU), test-time augmented"
python -X utf8 scripts/ensemble_decode.py --runs $R/gru_all_cont_s0,$R/gru_all_s1,$R/gru_all_s2,$R/gru_copy_s0 --out $R/gru_all_ens4 --dataset protorom_raw --orders 5 > results/logs/ensemble_decode_ens4_tta.log 2>&1
python -X utf8 scripts/rerank_crf.py --dataset protorom --run $R/gru_all_ens4 --crf $CRF --suffix _tta --n_cands 10 --lams 0.3,0.5,0.7,1,1.5 --mus $MUS --lexicon $LEX > results/logs/rerank_tta_lex_ens4.log 2>&1
grep -h TEST results/logs/rerank_tta_lex_ens4.log
log "final ensembles and analysis"
python -X utf8 scripts/ensemble3.py > results/logs/ensemble3.log 2>&1
cat results/logs/ensemble3.log
python -X utf8 scripts/analyze_round3.py > results/logs/analyze_round3.log 2>&1
log "improve3 post done"
