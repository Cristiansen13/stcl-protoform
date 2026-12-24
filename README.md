# From Reflexes to Etymons: Classical, Neural and LLM Approaches to Proto-word Reconstruction

STCL course project (University of Bucharest). Author: Mihai Strejaru.

Moving the project or resuming it elsewhere: read `HANDOFF.md` first (the state at the end of round 12, what must travel, the rounds ahead and what a GPU changes for each, the options passed over, the papers it can produce).

The project reconstructs the ancestral word (proto-form) of a cognate set:
Latin etymons from Romanian/Italian/French/Spanish/Portuguese reflexes
(ProtoRom, Dinu et al. 2024; Meloni et al. 2021 public subset) and Middle
Chinese readings from eight Sinitic varieties (WikiHan, Chang et al. 2022;
Hóu 2004).  Deliverables:

* `paper/` – LaTeX technical report (`main.tex`, compiled to `main.pdf`)
* `slides/` – Beamer presentation
* `src/protorec/` – code (data, alignment, metrics, baselines, CRF ensemble, GRU
  seq2seq, Transformer, LLM components, end-to-end application)
* `scripts/` – experiment drivers and analysis
* `results/` – metrics, predictions, logs of every run

## Setup

```bash
pip install -r requirements.txt          # Python 3.10+, CPU is enough
# optional, for the LLM experiments: install Ollama and pull the models
ollama pull qwen2.5:7b && ollama pull qwen2.5:1.5b
```

Raw data lives in `external/` (not redistributed here):

* `external/dinu-emnlp2024/data/protorom_database/*.csv` – ProtoRom
  (attachment of https://aclanthology.org/2024.emnlp-main.362/)
* `external/wikihan/` – https://github.com/cmu-llab/wikihan (CC0)
* `external/acl-2023/data/` – public Romance subsets and Hóu splits of
  https://github.com/cmu-llab/acl-2023
* `external/dpd/data/chinese_wikihan2022/` – official WikiHan splits of
  https://github.com/cmu-llab/dpd

## Reproducing the experiments

```bash
export PYTHONPATH=src
python scripts/prepare_data.py                       # splits + data/stats.json
python scripts/run_classic.py --dataset protorom_all5 --tune   # baselines, kNN, CRF, LogReg
python scripts/run_classic.py --dataset protorom --window 2 --c1 0.05 --c2 0.05
python scripts/run_neural.py --jobs tune             # hyper-parameter search (WikiHan)
python scripts/run_neural.py --jobs main --workers 3 --threads 4 \
       --t_cfg '{"d_model":128,"layers":3,"ff":256,"dropout":0.2,"lr":0.001,"label_smoothing":0.1}' \
       --g_cfg '{"hidden":256,"layers":1,"dropout":0.2,"lr":0.001}'
bash scripts/run_llm_chain.sh                        # LLM reconstruction (Ollama)
python scripts/run_llm.py --dataset protorom --task rerank --preds results/protorom/transformer_s0/predictions_test.jsonl --n 150
python scripts/run_llm.py --dataset protorom --task categorise --preds results/protorom/transformer_s0/predictions_test.jsonl --n 200
python scripts/analyze.py                            # figures + LaTeX tables
python scripts/explain.py --run results/protorom/transformer_s0
```

### Improvement study (ProtoRom)

```bash
bash scripts/run_improve.sh                       # controlled GRU variants: batch 32 / raw forms / +single-reflex rows / all + augmentation
python scripts/rerank_crf.py --dataset protorom --run results/protorom_raw/gru_all_s0 --crf results/protorom/classic/crf.pkl
python scripts/ensemble.py --runs results/protorom_raw/gru_all_s0,results/protorom_raw/gru_b32_s0 --crf results/protorom/classic/predictions_crf_test.jsonl
```

Headline numbers on the ProtoRom test set (1,898 sets): GRU on lemmas 60.5% →
GRU on raw dictionary forms 66.7% → + CRF-consistency re-ranking 69.9% →
augmented GRU (raw forms + 20,705 single-reflex rows + reflex dropout) +
re-ranking 71.0% → + test-time augmentation over reflex orders 72.6% →
majority vote of seven systems 74.1% (published GPU-trained result: 73.1%) →
round 3: + Latin-lexicon term in the re-ranker 77.5% (single seed) → three-seed
decoding ensemble + TTA + CRF + lexicon re-ranking 79.0% → mixed decoding
ensemble of the GRU seeds and the Transformer 80.8% (every step significant
under a paired bootstrap).
On WikiHan a decoding ensemble of the four models reaches 58.2% on the official
split (published best: 57.3%).

Round two also adds a reflex-prediction (proto→daughter) model and re-ranker
(`--task reflex`, `scripts/rerank_p2d.py`), test-time augmentation
(`scripts/tta_decode.py`) and the multi-system ensemble (`scripts/ensemble2.py`).

### Improvement round 3 (decoding ensembles, Latin lexicon, copy mechanism, web demo)

```bash
python scripts/latin_lexicon.py --run results/protorom_raw/gru_all_s0 --preds predictions_test_tta_rerank_crf.jsonl   # data/latin_lexicon.json from Whitaker's Words
python scripts/ensemble_decode.py --runs results/protorom_raw/gru_all_s0,results/protorom_raw/gru_all_s1,results/protorom_raw/gru_all_s2 --out results/protorom_raw/gru_all_ens --orders 5
python scripts/rerank_crf.py --dataset protorom --run results/protorom_raw/gru_all_ens --crf results/protorom_raw/classic/crf.pkl --suffix _tta --n_cands 10 --lexicon data/latin_lexicon.json
bash scripts/run_improve3.sh && bash scripts/run_improve3_post.sh   # copy-mechanism GRU (--copy), continued training, TTA + re-ranking, ensemble3.py
```

The lexicon (`external/whitakers/DICTLINE.GEN`, downloaded from
https://github.com/mk270/whitakers-words) is expanded into the citation forms
that the ProtoRom database uses (nominatives, infinitives, Proto-Romance
oblique forms, participles and -tio/-tor derivations) and used as a soft
re-ranking feature `mu * [candidate in lexicon]` next to the CRF-consistency
term.

### Web demo

```bash
python -m uvicorn --app-dir src protorec.web:app --port 8765     # http://localhost:8765
```

The page takes the reflexes of one cognate set and shows the reconstruction of
every system (alignment majority, CRF ensemble, Transformer, three-seed GRU
ensemble with test-time augmentation), the re-ranking table that explains the
final answer (sequence-to-sequence score, per-language CRF-consistency score,
lexicon membership) and the attended reflex character for every output
character; the same is available as JSON from `POST /api/reconstruct`.

The round-4 demo also shows, for the final answer, the *round trip* (every given
reflex regenerated by the reflex-prediction model), the *sound laws* it uses
(each correspondence with the reliability of its rule in the mined rule book,
irregular ones highlighted) and a feedback line whose judgements are stored in
`data/feedback/<family>.jsonl` (extra training data for active learning); a
second form predicts the reflexes of an etymon. JSON: `POST /api/reflexes`,
`GET /api/soundlaws?family=romance&lang=FR`, `POST /api/feedback`.

### Round 4: beyond the reconstruction pipeline

```bash
python scripts/soundlaws.py --dataset protorom_raw --final results/protorom_raw/gru_tr_ens4/predictions_test_tta_rerank_lex.jsonl
python scripts/soundlaws.py --dataset wikihan --final results/wikihan/ens4/predictions_test.jsonl
python scripts/run_cognates.py --dataset protorom_raw --decode      # cognate detection, set assembly, end-to-end test
python scripts/iterate_cognates.py --assemble                        # round 5: assemble the dev and test word lists
python scripts/ensemble_decode.py --runs <4 members> --dataset protorom_iter --splits dev --orders 5 --out results/protorom_iter/gru_tr_ens4
python scripts/iterate_cognates.py --tune && python scripts/iterate_cognates.py --test   # split / merge / re-decode loop
python scripts/reassemble_cognates.py --dev --test --ablation --then_loop   # round 6: second-stage detector, re-assembly
python scripts/reassemble_cognates.py --dev --test --start round5        # ... started from the round-5 result
python scripts/reassemble_cognates.py --dev --sweep 1,3,5,10,1d,5d,10d --max_iter 0 --tag _sweep   # round 7: candidate sets on dev
python scripts/reassemble_cognates.py --dev --test --doublets --ablation   # round 7: doublet-aware re-assembly
python scripts/reassemble_cognates.py --dev --test --nbest 5 --doublets    # ... with candidates from the n-best lists
python scripts/analyze_doublets.py                                        # where the doublet words go; the fed-form oracle
python scripts/families_cognates.py --family lalo --concepts --pool all    # round 8: detection + second stage on a List family
python scripts/families_cognates.py --family lalo --concepts --pool same   # ... second stage trained on the same re-split's dev list
python scripts/families_cognates.py --family lalo --pool all              # ... without the concept block (the ProtoRom protocol)
python scripts/families_cognates.py --family purus --concepts --pool all --no_distractors   # control: the held-out sets' words only
python scripts/partial_cognates.py --family burmish --block morpheme --same --pool all   # round 9: morpheme-level lists, the block follows the morphemes
python scripts/partial_cognates.py --family burmish --block concept --pool all           # ... round 8's block on the morpheme list (reference)
python scripts/partial_cognates.py --family burmish --block concept --same --pool all    # ... same-language links and propagation only
python scripts/partial_cognates.py --family burmish --block morpheme --pool all          # ... cross-slot candidates, one morpheme per language
python scripts/cross_slot_scorer.py --family burmish --block morpheme --same --pool all   # round 10: the second stage with the cross-slot features
python scripts/cross_slot_scorer.py --family burmish --block morpheme --same --feats detector,support   # ... ablation by feature group
python scripts/lingpy_baselines.py --family purus,karen,bai,lalo,burmish --level word   # round 11: the LingPy detectors on the round-8 lists
python scripts/lingpy_baselines.py --family burmish,karen --level morpheme             # ... Partial (+ glossless merge) on the round-9 lists
python scripts/lingpy_baselines.py --family lalo --level word --methods singletons,slot --add   # ... the trivial partitions added to a results file
python scripts/sca_chain.py --family purus,karen,bai,lalo,burmish --level word          # round 12: SCA / LexStat distances in both stages, first stage chosen on dev
python scripts/sca_chain.py --family lalo --level word --stage1 all,sca --force_stage1 sca   # ... the SCA distance forced as the first stage
python scripts/sca_chain.py --family lalo --level word --stage2 none                       # ... the round-8 second stage on the new first stage
python scripts/sca_chain.py --family burmish,karen --level morpheme                        # ... the round-10 chain with the distances between morphemes
python scripts/sca_chain.py --protorom                                                     # ... the round-4 detector on ProtoRom with the SCA distance
python scripts/sca_chain.py --family bai --level word --stage1 all,sca --force_stage1 sca --stage2 dist_all   # ... the round-8 detector's probability restored in the second stage
python scripts/slot_chain.py --family bai --stage1 all,slot --force_stage1 slot --select bcubed --tag r13_fixed_slot   # round 13: the slot-trained first stage (the method)
python scripts/slot_chain.py --family bai --select bcubed                                  # ... six first-stage variants chosen on dev (r13_bcubed); --select words: by dev words right
python scripts/analyze_round13.py --tags r13_bcubed,r13_fixed_slot,r13_fixed_slot_is --tex   # ... the comparison with round 12 and paper/tables/slot_word.tex
python scripts/sca_chain.py --family bai --level word --stage1 all,all_cs,surface_sca_cs,all_sca_cs,sca --max_iter 0 --tag sca_word_cs1   # ... first stages with concept-slot negatives
python scripts/sca_chain.py --protorom_assemble && python scripts/reassemble_cognates.py --dev --test --nbest 5 --doublets --iter protorom_iter_sca --pairs _sca --threshold 0.8 --tag _sca_nb5_dbl   # ... the round-7 second stage on the SCA assembly of ProtoRom
python scripts/analyze_sca_chain.py --family purus,karen,bai,lalo,burmish                   # ... why the words do not follow the B-cubed F (set kinds, paired words)
python -m protorec.app --reflexes-of noctem                          # the second direction: etymon -> reflexes
python scripts/prepare_families.py --runs 5                          # Bai, Burmish, Karen, Lalo, Purus (List et al. 2022)
python scripts/run_families.py --runs 5 --workers 3 --threads 4      # whole pipeline on every re-split
python scripts/analyze_families.py && python scripts/analyze_round4.py
```

* **Sound laws** (`protorec.soundlaws.RuleBook`): the correspondences of every
  training alignment are counted per proto token and context (left / right
  proto neighbour, or their vowel / consonant / tone class, with back-off); the
  result is a readable rule book per language (`results/<dataset>/soundlaws.md`,
  JSON for the demo), a regularity score for any reflex given a candidate
  proto-form, and the link between reconstruction errors and irregular reflexes.
* **Cognate detection and set assembly** (`protorec.cognates`): the step before
  reconstruction. Pairs of words are classified with surface similarity, PMI
  sound-correspondence alignment scores and the agreement of the per-language
  CRF reconstructions; sets are assembled by constrained average-linkage
  clustering (test B³F 77.5 against the etymon groups; 51.2 from surface
  similarity alone) and fed to the final pipeline (`data/protorom_auto`), which
  gives the end-to-end accuracy from raw word lists: 67.0% of the test words
  receive their etymon, against 80.3% from the gold sets.
* **Iterated assembly and reconstruction** (round 5, `scripts/iterate_cognates.py`):
  the reconstruction of every assembled set feeds back into the assembly — a
  member whose reflex the CRF of its language cannot derive from it is split
  off, two sets with no language in common whose reconstructions agree are
  merged, and every changed set is re-decoded with the final system (nothing
  is retrained; thresholds tuned on the assembled dev word list). Two
  iterations raise the test assembly from B³F 77.5 to 85.3 (etymon groups
  recovered exactly 52% → 64%, mixed sets 16% → 5%) and the end-to-end word
  accuracy from 67.0% to 70.5% (gold sets: 80.3%); 87% of the words split off
  and 84% of the merges are right, and the reflex-prediction model as the
  split signal gives the same assembly (92% of the words in the identical set).
* **The set-level reconstruction inside the detector** (round 6,
  `scripts/reassemble_cognates.py`): a second-stage detector scores every
  candidate pair from the round-4 probability and from what the reconstructions
  of the two words' current sets say (derivability of each reflex from the
  other set, agreement and confidence of the reconstructions, shape of the
  sets), the words are re-clustered from scratch, the changed sets re-decoded,
  and the cycle repeats; trained on the assembled dev word list, tuned there out
  of fold. Test: B³F 77.5 (round 4) → 85.3 (round 5) → 87.8, etymon groups
  recovered exactly 52% → 64% → 71%, the detector's pairwise F1 52.9 → 77.6,
  word accuracy 67.0% → 70.5% → 72.9% (gold sets: 80.3%). The round-5 loop on
  top of it hurts, and starting it from the round-5 result ends at the same
  place: the second stage contains the loop.
* **Doublets and the candidate set** (round 7, `--nbest`, `--doublets`,
  `scripts/analyze_doublets.py`): the gold pairs outside the candidate set are
  two thirds doublets (two forms of one language for one etymon, PT *ala* /
  *asa*: 18% of the groups, a tenth of the words), which a one-word-per-language
  assembly can never hold (ceiling B³F 92.7 on test), and one third blocking
  (surface NED > 0.6). Candidates from the n-best lists recover 0.4 points of
  candidate recall and +0.3 B³F; same-language pairs scored by the same second
  stage and admitted through a doublet threshold tuned on dev take the test
  assembly from B³F 87.8 to 91.0, the etymon groups recovered exactly from 71%
  to 77%, the detector's pairwise F1 from 77.6 to 82.2, and the word accuracy
  from 72.9% to 73.4% only: a doublet is right as often as the set it joins
  (74% of the admissions are right), and which form is fed to the reconstructor
  hardly matters (an oracle over the two forms gains 3 points on 205 sets).
* **Five more families** (`external/listrec`, cloned from
  github.com/lingpy/supervised-reconstruction-paper): the same recipe (CRF,
  augmented GRU and Transformer, TTA, decoding ensemble, CRF re-ranking) on
  five random re-splits each, compared with the published SVM / CorPaR B-cubed
  scores.
* **The second stage on the five families** (round 8,
  `scripts/families_cognates.py`, `--concepts`, `--pool {same,all}`,
  `--no_distractors`; tests `tests/test_round8.py`): the round-6 chain end to
  end on Bai, Burmish, Karen, Lalo and Purus over the five re-splits, with the
  cognate id as the gold group (the proto-forms are coarse: Proto-Lalo *a¹ is
  the proto-form of seven sets), the *distractors* of every concept slot in the
  dev / test word lists (the words whose set has no proto-form; without them
  the task is trivial: B³F 98.6 / 99.5 on Purus / Karen from surface
  similarity), a first-stage feature set chosen on dev, and the second stage
  trained on the own dev list or on the pooled dev lists of the re-splits (test
  sets masked). With the concept block of lexicostatistical word lists the
  first stage alone reaches B³F 87–97 on four families, the second stage adds
  up to 4 points (Lalo 87.1 → 90.9, Purus 95.7 → 97.9; Karen and Bai
  unchanged) and the word accuracy from the raw lists is within 0.6–1.7 points
  of the gold sets; without the block the set-level features are worth 5–14
  points (Bai 57.1 → 71.2, Karen 71.5 → 81.5, Lalo 55.0 → 60.2) but stay 6–27
  points below the block; the CRF-agreement feature is dropped by the dev
  choice on Purus and Karen; Burmish (partial, morpheme-level cognate sets,
  43% of the gold pairs across concept slots) is out of reach of both stages.
  Tables `paper/tables/families_stage1.tex`, `families_cognates.tex`
  (`scripts/analyze_round4.py`).
* **Partial cognates: the morpheme as the unit** (round 9,
  `scripts/partial_cognates.py`, `--block {concept,morpheme}`, `--same`,
  `--max_per_lang`, `--oracle {cross,all}`; tests `tests/test_round9.py`):
  Burmish's cognate ids are morpheme-level and cross-semantic (10% span
  several concepts; half of the gold pairs of a morpheme-level test list cross
  the concept slots), which is why round 8 could not assemble it. Round 9 puts
  every morpheme occurrence in the word lists (146 round-8 words + 42 other
  occurrences + 174 distractors per test list) and lets the block follow the
  morphemes: same-language links between occurrences of one morpheme, candidates
  propagated through them, cross-slot pairs through the round-4 blocking, up to
  four morphemes of a language per set behind round 7's gate. The candidate
  recall goes from 46 to 95%, and an oracle that scores the new pairs by the gold
  assembles at B³F 88.7 (49.5% of the morphemes right, gold groups 51.8), so the
  sets are in the candidate set; but neither stage scores the cross-slot pairs
  (72.1), the second stage's iterations lower the pooled dev word accuracy while
  raising the test assembly (dev and test disagree; the dev choice is kept), the
  round-8 chain on the morpheme list stays the best (73.4, 44.4% of the
  morphemes), and on Karen, where nothing crosses the slots, the wider block
  costs 11 points. Table `paper/tables/partial_cognates.tex`.
* **A scorer for the cross-slot pairs** (round 10, `scripts/cross_slot_scorer.py`,
  `--feats {all,detector,propagation,support,structure}`; tests
  `tests/test_round10.py`): the second stage gets 14 features of a pair that
  the word list gives without labels — the pair's own first-stage probability,
  the propagation through the same morpheme in another word, how many
  languages of the list have the same morpheme in both concept slots (a
  colexification signal), the structure of the two source words (morphemes,
  position, the cognacy of the *other* morphemes) — in four groups for an
  ablation. Burmish at the morpheme level: B³F 72.1 → 79.9 (the round-8 chain on
  the same list 73.4, the oracle 88.7), exact sets 4 → 16%, pair F1 35 → 53
  (cross-slot 27 → 42), morphemes right 36.5 → 44.6% (gold groups 51.8), three
  iterations chosen everywhere with dev and test agreeing again; the groups are
  complementary (detector alone +3.2, + structure 77.3, all four 79.9). Karen is
  repaired (85.4 → 97.2; no cross-slot pair predicted where none crosses the
  slots), so the block that follows the morphemes is safe on any family. What is
  left is cross-slot precision (35%). Table `paper/tables/cross_slot.tex`.
* **The LingPy baselines on the same lists** (round 11, `scripts/lingpy_baselines.py`,
  `--level {word,morpheme}`, `--methods`, `--add`; tests `tests/test_round11.py`):
  SCA, LexStat (UPGMA and Infomap), the edit distance, Turchin's classes and,
  at the morpheme level, Partial with a glossless cross-semantic merge, run on
  the round-8 / round-9 lists with the project's metrics, at the published
  thresholds and at thresholds tuned on the pooled dev lists, the assembly
  reconstructed by the family's own reconstructor, two trivial partitions as
  calibration. Word level: the chain and LexStat within a point on Purus and
  Karen, SCA four to six points ahead on Bai and Lalo (the words reconstructed
  level or in the chain's favour), nothing beats the singletons on Burmish;
  morpheme level: round 10 six points above the best Partial variant on
  Burmish (79.9 vs 73.8), Partial + Infomap a point ahead on Karen (98.4 vs
  97.2). Tables `paper/tables/lingpy_word.tex`, `paper/tables/lingpy_morpheme.tex`.
* **SCA inside the chain** (round 12, `scripts/sca_chain.py`, `--level
  {word,morpheme}`, `--stage1`, `--force_stage1`, `--stage2
  {dist,dist_all,none}`, `--protorom`, `--protorom_assemble`; diagnostic
  `scripts/analyze_sca_chain.py`; tests `tests/test_round12.py`): the SCA and
  LexStat distances, computed as LingPy's clustering computes them, as two
  features of both stages of the chain, and the distance alone as an
  unsupervised first stage under the chain's one-word-per-language clustering
  (LingPy's partition with the constraint); eight first-stage variants chosen
  on dev, three of them with concept-slot negatives. The SCA distance alone is
  the best first stage on Purus, Karen, Bai, Lalo (96.7 / 97.1 vs 89.7 / 87.1
  for round 8's detector on the two tonal families) and ProtoRom (80.9 vs
  77.1), the chain ends at 97–98 on the four concept-slot families; but the
  supervised detector cannot take the alignment in as a feature (its training
  pairs are not the pairs of a concept slot) and the words reconstructed do
  not follow the sets (the alignment splits the few sets with regular but
  divergent correspondences, which the CRF agreement joined and the
  reconstructor needs whole; Bai 50.1 → 47.4% of the words). Morpheme level:
  level with round 10 on Burmish (79.2 vs 79.9), 98.1 on Karen (97.2); the
  forced SCA first stage reconstructs 46.1% of the Burmish morphemes (round 10:
  44.6). ProtoRom: the SCA distance alone is the better first stage by B³F (80.9 vs 77.1) and not by the words, and the round-7 second stage run on it ends where it ended (90.8 vs 91.0 B³F, 73.0 vs 73.4% of the words). Tables `paper/tables/sca_word.tex`,
  `sca_morpheme.tex`, `sca_protorom.tex`.
* **A first stage trained on the lists it is run on** (round 13,
  `scripts/slot_chain.py`, `--select {bcubed,words}`, `--force_stage1`;
  report `scripts/analyze_round13.py`; tests `tests/test_round13.py`; run on
  the UPB cluster, `cluster/jobs/r13_*.sh`): the training split turned into
  concept-slot word lists like dev and test, every cross-language pair of a
  slot a training pair, one classifier on the surface features, PMI, CRF
  agreement and SCA / LexStat distances (CRF / PMI out of fold by concept).
  As good as the SCA distance by B³F and as the CRF agreement by the words;
  with it fixed the chain ends at 98.9 / 98.6 / 97.3 / 96.9 on Purus / Karen
  / Bai / Lalo and reconstructs 56.3 / 45.5 / **50.7** / 63.1% of the words
  (gold sets 57.6 / 46.1 / 50.7 / 63.7). The per-re-split choice among
  variants on the small dev lists does not find it (by B³F or by the words);
  the out-of-fold features do not matter; Burmish loses words (35.3). Table
  `paper/tables/slot_word.tex`.
* **GPU runs** (`cluster/`, HANDOFF §3): `--device`, SLURM scripts for the UPB
  cluster, `scripts/run_plan.py` (TSV plans of trainings, several at a time
  on one GPU, resumable across 12-h jobs), round-14 plans and report
  (`scripts/r14_plans.py`, `scripts/r14_report.py`).
* **Packaging**: `pip install -e .[web]` gives the console scripts `protorec`
  (CLI), `protorec-train` and `protorec-web`.

A single model can be trained with, e.g.

```bash
python -m protorec.train --dataset wikihan --model transformer --phon --seed 1 --ablate
```

## End-to-end application

```bash
python -m protorec.app --it testa --fr tête --ro țeastă --es testa --pt testa
python -m protorec.app --dataset wikihan --Cantonese "hyːn˧˥" --Mandarin "t͡ɕʰy̯ɛn˨˩" --Hakka "kʰi̯en˧˩"
python -m protorec.app --it lupo --es lobo --pt lobo --llm qwen2.5:7b     # adds an LLM opinion
```

The application prints the reconstruction of every system (alignment
majority, CRF ensemble, GRU, Transformer with its n-best list and the source
characters each output character attended to, and optionally a
retrieval-augmented LLM reconstruction and LLM re-ranking).

## Results at a glance (exact-match test accuracy, %)

| Dataset | CRF ensemble | GRU | Transformer | Best pipeline | Published |
|---|---|---|---|---|---|
| ProtoRom (lemmas, our split) | 60.4 | 60.5 | 57.6 | 78.7 single model / 80.8 mixed decoding ensemble (round 3: TTA + CRF + lexicon re-ranking) | 73.1 |
| WikiHan (official split) | 38.4 | 54.4 | 51.8 (52.2 + PanPhon) | 58.2 (4-model decoding ensemble, round 3) | 55.6 / 54.6 / 57.3 |
| Rom-phon (public subset) | 37.2 | 34.2 (38.3 + PanPhon) | 14.6 | 38.3 | 36.7 / 41.4 |
| ProtoRom-all5 | 50.8 (LogReg 53.9) | 36.7 | 5.5 | 53.9 | 60.4 / 59.9 |

The classical numbers on phonetic data were corrected in round 4 (a token
re-splitting bug in the CRF / LogReg output; see `EXPERIMENT_LOG.md` section 10).

Five families of List, Forkel & Hill (2022), B-cubed F / exact accuracy (%),
means over 5 random 80/10/10 re-splits (published numbers: 100 random 90/10 splits):

| Family (sets / languages) | CRF ensemble | GRU | Transformer | ens. + TTA + CRF re-ranking | Published SVM / CorPaR |
|---|---|---|---|---|---|
| Bai (459 / 9) | 0.695 / 40.0 | 0.676 / 30.4 | 0.694 / 39.1 | **0.781** / 49.1 | 0.785 / 0.749 |
| Burmish (269 / 8) | 0.816 / 55.6 | 0.756 / 37.0 | 0.705 / 31.1 | **0.834** / 51.9 | 0.839 / 0.832 |
| Karen (365 / 10) | 0.766 / 43.3 | 0.797 / 45.6 | 0.712 / 36.7 | **0.832** / 47.8 | 0.870 / 0.856 |
| Lalo (1,251 / 7) | 0.693 / 58.9 | 0.707 / 57.3 | 0.669 / 55.4 | **0.729** / 62.4 | 0.723 / 0.685 |
| Purus (199 / 3) | **0.812** / 60.0 | 0.752 / 51.0 | 0.517 / 15.0 | 0.790 / 58.0 | 0.901 / 0.869 |
Full tables, the step-by-step improvement study (three rounds) and the list of
things that did not work are in `EXPERIMENT_LOG.md`; the paper
(`paper/main.pdf`) discusses all of it.

## Project layout

```
paper/          main.tex, refs.bib, figures/, tables/  (tables and figures are generated)
slides/         slides.tex (Beamer, reuses paper/figures and paper/tables)
src/protorec/   data.py align.py metrics.py baselines.py classic.py nn.py train.py llm.py app.py web.py
                soundlaws.py (rule books) cognates.py (cognate detection / set assembly)
scripts/        prepare_data, run_classic, run_neural, run_llm, analyze, explain, correspondences,
                rerank_crf (CRF + lexicon), rerank_p2d, tta_decode, ensemble_decode, latin_lexicon,
                ensemble, ensemble2, ensemble3, analyze_round3, run_*.sh chains,
                soundlaws, run_cognates, prepare_families, run_families, analyze_families, analyze_round4
data/           generated splits (jsonl) + stats.json, latin_lexicon.json, protorom_auto (assembled sets),
                <family>_r<k> re-splits, feedback/ (demo judgements)
results/        every run: metrics.json, predictions_*.jsonl, log.csv, model.pt; soundlaws.{json,md}
external/       raw data repositories (not redistributed)
tests/          sanity tests (python tests/test_basic.py; test_round3.py; test_round4.py)
EXPERIMENT_LOG.md  what was tried and what it gave
ROADMAP.md         where to take the project next
```

## Building the paper and the slides

```bash
cd paper  && latexmk -xelatex main.tex
cd slides && latexmk -xelatex slides.tex
```
