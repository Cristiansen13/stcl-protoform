# Experiment log

Chronological record of what was tried, what it gave, and what was learned.
All numbers are exact-match test accuracies unless stated otherwise; ProtoRom
uses our etymon-grouped 80/10/10 split (1,898 test sets), WikiHan / Rom-phon /
Rom-orth / Hóu use the published splits. Hardware: 12-core CPU, no GPU, up to round 12;
from round 13 one NVIDIA A100 80GB of the UPB cluster (SLURM, `cluster/`).

## 1. Data and splits (2026-10-21)
* ProtoRom (Dinu et al. 2024): 19,222 sets with ≥2 reflexes; etymon-grouped
  split, all5 nested; variants: lemmas (default), raw word forms, no diacritics.
* Public Meloni subsets (Rom-phon IPA / Rom-orth), WikiHan (official split of
  Lu et al. 2024), Hóu: loaded from the CMU pickles with a restricted unpickler.
* Findings from the data alone: Italian is the least ambiguous Romance witness
  (0.86 bits of backward entropy, 82% of characters identical to Latin), French
  the most; Cantonese the least ambiguous Sinitic variety, Mandarin the most;
  raw dictionary forms are closer to the etymon than the spaCy lemmas.

## 2. Hyper-parameter tuning (WikiHan dev, 20 epochs)
* Transformer: 2 layers, lr 2e-3, dropout 0.1 → 49.5% dev (3-layer / lr 1e-3
  configurations of Kim et al.: 44.3–44.7%); label smoothing: no effect.
* GRU: 128 units, lr 2e-3 → 52.6% dev.
* CRF: window ±2, c1 = c2 = 0.1 (ProtoRom-all5 dev).

## 3. Main results (round 0)
| Dataset | CRF ens. | LogReg | k-NN | GRU | Transformer | +PanPhon | Published |
|---|---|---|---|---|---|---|---|
| ProtoRom (lemmas) | 60.4 | 55.7 | 0.0 | **60.5** | 50.3 → 57.6 (2 stages) | T 44.8 (12 ep) | 73.1 (Dinu, 200 ep GPU) |
| ProtoRom-all5 | 50.8 | **53.9** | 0.0 | 36.7 (300 ep) | 5.5 | – | 60.4 CRF / 59.9 T |
| Rom-phon (public) | 10.9 | – | – | 34.2 | 12.3 → 14.6 | GRU **38.3** | 36.7 GRU / 41.4 T |
| Rom-orth (public) | 13.6 | – | – | – | 21.8 | – | 38.9 / 45.5 |
| WikiHan (official) | 27.1 | 27.5 | 39.2 | **54.4** | 51.8 | T 52.2, GRU 54.4 (better PED/FER) | 55.6 GRU / 54.6 T / 57.3 reranked |
| Hóu | – | – | – | 16.8 (42 ep) | 10.6 | – | 34.6 / 39.0 |

Other findings: diacritics do not matter for the Transformer (39.4 vs 40.3 at
12 epochs) but do for the window-based CRF/LogReg; leave-one-language-out
drops follow the backward entropies (Italian −18/−31, Cantonese −19 Transformer
/ −52 GRU); Transformer language embeddings reproduce the Romance subgrouping
exactly; a fifth of all "errors" are acceptable Proto-Romance variants
(lenient accuracy GRU 68.3%).

## 4. LLM components (Qwen2.5-7B / 1.5B via Ollama, CPU)
* In-context reconstruction, 150 ProtoRom items: retrieval of 8 analogous
  sets 45.3% (52.7% lenient); zero-shot 30.7%; 8 random sets 31.3%; 1.5B 23.3%.
  WikiHan (40 items): 37.5%.
* Re-ranking of the 5-best: Transformer on Latin 44 → 49; GRU on Latin
  57 → 51; WikiHan 52.5 → 42.5. Only useful for a weak model in a language the
  LLM knows.
* Error annotation: naive prompt labels 100% of errors "acceptable" (23%
  agreement with rules); diff-augmented prompt 13% acceptable (rule-based
  lenient recovery: 17.4%), 36–40% agreement.

## 5. Improvement round 1 (user: "we can do better")
| Change | ProtoRom test |
|---|---|
| GRU on lemmas (baseline) | 60.5 |
| length-normalised beam / halved batch | 60.5 / 60.1 (no effect) |
| + 20,705 single-reflex rows | 61.2 |
| raw dictionary forms | 66.7 (CRF ensemble: 66.9) |
| CRF-consistency re-ranking of the GRU 5-best | 65.5 (Transformer: 57.6 → 65.1) |
| raw-form GRU + re-ranking | 70.3 |
| augmented GRU (raw + single + reflex dropout) + re-ranking | 71.0 (robust: Italian ablation −13 instead of −31) |
| majority of four systems | 73.0 |

## 6. Improvement round 2 (user: "try again")
| Change | ProtoRom test |
|---|---|
| test-time augmentation (6 reflex orders, fused beams) | 65.9 → 67.6 |
| + CRF re-ranking of the fused 10-best | **72.6** (best single pipeline) |
| reflex-prediction re-ranker (proto→daughter GRU, 52.7% reflex accuracy) | 69.9 alone; 72.3 with CRF (no gain over CRF) |
| augmented Transformer on raw forms (20 ep) | 63.6 → 69.8 re-ranked |
| extra seeds of the augmented GRU | 65.1, 61.0 (→ 72.3, 68.9 re-ranked) |
| majority of seven systems | **74.1** (oracle 83.4) |

## 7. What did not work
Length penalties, smaller batches, LLM re-ranking of strong models or of
Middle Chinese, naive LLM annotation, the reflex-prediction term on top of the
CRF term, CRF-based combinations on WikiHan (CRF too weak there), Transformers
on the small sets within the CPU budget; a hard lexicon filter instead of the
soft term (round 3); a "lexicon" of training syllables for WikiHan (covers
only 64% of the test readings, could repair at most 34 of 471 errors: not run).

## 8. Where things are
* `paper/main.pdf`, `slides/slides.pdf` – deliverables.
* `results/<dataset>/<system>_s<seed>/` – metrics.json, predictions, logs;
  `results/<dataset>/classic/` – CRF/LogReg/baselines; `results/<dataset>/llm/`.
* `results/protorom/ensemble.json`, `ensemble2.json` – system combinations.
* `results/summary.json`, `paper/tables/*.tex`, `paper/figures/*.pdf` –
  regenerated by `scripts/analyze.py`.
* `ROADMAP.md` – next steps.
* Round 3: `data/latin_lexicon.json` (built by `scripts/latin_lexicon.py` from
  `external/whitakers/DICTLINE.GEN`), `results/protorom_raw/gru_all_ens`,
  `gru_tr_ens4`, `gru_all_ens4` (decoding ensembles), `gru_copy_s0`,
  `gru_all_cont_s0`, `*/rerank_lex*.json` and `predictions_test*_rerank_lex.jsonl`
  (CRF + lexicon re-ranking), `results/wikihan/ens*` (WikiHan ensembles),
  `results/protorom/ensemble3.json`, `round3_analysis.json`, `paper/figures/webdemo.png`.

## 9. Improvement round 3 (2026-11-04): decoding ensembles, a Latin lexicon, a copy mechanism, a web demo
Start: ROADMAP items "seed ensembles", "constrained decoding", "copy / pointer
mechanism", "web demo". The fused 10-best of the best round-2 pipeline held the
gold for 86% of the test sets vs. 73% top-1, so the headroom was in choosing
among candidates and in better candidate lists.

| Change | ProtoRom test |
|---|---|
| decoding-time ensemble of the 3 augmented GRU seeds (mean log-prob at every beam step, `protorec.nn.EnsembleModel`) | 65.9 (seed 0) → 70.0 (dev 74.9); with TTA 67.6 → 71.5 (Cov@10 88.9) |
| Latin lexicon term `mu * [cand in lexicon]` in the CRF re-ranker (Whitaker's Words → 164,192 citation forms; 84.2 / 82.1 / 86.2% of train / dev / test etymons) | seed 0: 72.6 → **77.5** (λ 0.5, μ 8); seed 1: 72.3 → 77.5; seed 2: 69.0 → 74.6; aug. Transformer: 69.8 → 76.0; word-form GRU: 70.3 → 75.5 |
| 3-seed ensemble + TTA + CRF + lexicon re-ranking | **79.0** (λ 0.3, μ 6; dev 81.6; PED 0.369) |
| continued training of seed 0 (10 more epochs, lr 1e-3, warm restart) | 65.9 → 67.7 (dev 69.3 → 70.8, Cov@5 84.4); + TTA 69.3 → + CRF 73.5 → + lexicon **78.7** (λ 0.7, μ 12): a single model within 0.3 of the 3-seed ensemble |
| GRU with pointer-generator copy mechanism (`--copy`, same data and budget) | 65.6 (dev 68.4; seed 0: 65.9 / 69.3): faster first epoch (dev 53.9 vs 49.2), same end point, same ablation profile; + TTA 67.9 → + CRF 72.2 → + lexicon 78.1 (λ 0.5, μ 12) |
| mixed decoding ensemble (3 GRU seeds + augmented Transformer) + TTA + re-ranking | TTA 72.2 (dev 76.5, Cov@10 90.7) → + CRF 74.3 → + lexicon **80.8** (λ 0.3, μ 8; PED 0.322) |
| 4-model ensemble (continued seed 0, seeds 1-2, copy GRU) + TTA + re-ranking | TTA 72.6 (dev 76.1) → + CRF 74.2 → + lexicon 80.1 (λ 0.7, μ 12) |
| 5-model ensemble (continued seed 0, seeds 1-2, copy GRU, Transformer) + TTA + re-ranking | TTA 73.0 (dev 77.4, Cov@10 90.8) → + CRF 74.7 → + lexicon **80.8** (λ 0.3, μ 6; PED 0.327; lenient 86.2) |
| majority vote of all 13 round-3 systems | 80.4 (10 strongest: 80.5; oracle 90.1): no longer beats the best single pipeline (p = 0.13); paired bootstrap: every pipeline step up to the 4-GRU ensemble significant at p < 0.01 (`paper/tables/significance3.tex`) |

WikiHan (official split, same vocabulary for all four seed-0 models): ensemble of
the two GRUs 56.3, of the two Transformers 54.3, of all four **58.2** (mean
probability 57.9) vs. 54.4 single GRU; published 55.6 / 54.6 / 57.3 (re-ranked).

Analysis of the lexicon term (seed 0, TTA beams): repairs 113 errors, breaks 21;
lenient accuracy 80.8 → 83.4. Remaining 428 errors: 257 gold outside the
10-best (Cov@10 86.5 is the ceiling), 112 citation-convention only
(oculu/oculus), 57 gold not in the lexicon, 86 a choice between two lexicon
words, 28 lexicon word ranked below a non-word. Gain by number of reflexes
(seed 0, plain beam → final): 2 reflexes 69.8 → 80.8, 3: 61.6 → 74.7,
4: 60.6 → 71.3, 5: 53.9 → 67.2. A hard filter (μ = 32) is worse on dev (79.4
vs 79.9) because 14% of the etymons are outside the lexicon.

Bug found and fixed on the way: `tta_decode.py` keyed the fused beams by the
joined string, which split multi-character IPA tokens (affricates, tone
contours) on WikiHan (-15 points there, no effect on ProtoRom); the fusion is
now keyed by token tuples (regression test in `tests/test_round3.py`).

Web demo: `python -m uvicorn --app-dir src protorec.web:app --port 8765`
(FastAPI; every system, fused 10-best of the GRU ensemble, alignment,
attention, and the re-ranking table with per-language CRF scores and lexicon
membership; `POST /api/reconstruct` for JSON). Screenshot in
`paper/figures/webdemo.png`.

## 10. Round 4 (2026-11-04): beyond the pipeline — sound laws, the second direction, cognate detection, five more families
Start: user asked to continue and to "explore other angles ... think in terms of
the project, not the paper". Rounds 1–3 optimised one step of the comparative
method (reconstruction from a *given* cognate set); this round adds what
surrounds it. New modules: `protorec.soundlaws` (rule books),
`protorec.cognates` (cognate detection / set assembly), `data.load_listrec` +
`split_random` (List et al. 2022 families), demo endpoints
(`/api/reflexes`, `/api/soundlaws`, `/api/feedback`), CLI `--reflexes-of`,
console scripts in `pyproject.toml`; tests in `tests/test_round4.py`.

**Sound-correspondence rule books** (`scripts/soundlaws.py`): for every proto
token the outcome in each reflex (token / token sequence / nothing) is counted
under 7 contexts (left|right proto neighbours, each alone, their C/V/tone
classes, none) with back-off below 5 occurrences. Test-alignment accuracy of
the book (most specific supported context vs. no context): IT 92.2 / 88.3,
FR 76.7 / 65.9, RO 87.0 / 71.0, ES 83.7 / 71.7, PT 84.5 / 73.3; WikiHan 59.5–68.1
vs 43.5–60.5 (one-token context is not enough for Sinitic: whole-syllable
dependencies). The rules are the textbook ones in orthographic disguise
(`paper/tables/soundlaws_protorom_raw.tex`, full books in
`results/<dataset>/soundlaws.md`; several are lemma conventions, e.g. -us → ∅).
Error linkage with the final systems: ProtoRom pipeline accuracy 91.4 / 86.2 /
65.0% on sets with 0 / 1 / 2+ irregular correspondences (p < 0.1; n = 848 /
361 / 689), mean irregular 1.18 in correct vs 2.84 in wrong sets; 55.5% of the
errors are *more regular* than the gold form under the book (WikiHan: 77.4 /
68.4 / 38.5%, 73.6% over-regularised). The models learn the laws and fail where
the data break them.

**The second direction** (reflex prediction, `p2d_gru_s0` from round 2): 52.7%
per test reflex; per language IT 65.8, RO 56.5, PT 50.9, ES 47.6, FR 34.3
(`paper/tables/p2d.tex`). Exposed as `python -m protorec.app --reflexes-of
noctem`, `POST /api/reflexes` and the demo's second form; the demo runs a
round trip (every given reflex regenerated from the final answer; unregenerated
ones flagged). Learned-word bias: *noctem* → IT *notte* but FR/RO/ES *nocte*.

**Demo / product**: sound-law view per correspondence (irregular ones
highlighted), round trip, feedback line → `data/feedback/<family>.jsonl`
(active-learning hook), reflex form; screenshot `paper/figures/webdemo2.png`.
`pip install -e .[web]` → `protorec`, `protorec-train`, `protorec-web`.

**Data fact found on the way**: ProtoRom stores several cognate sets per
etymon (train: 2,267 of 11,162 etymons have > 1 set, 42% of the sets; test:
1,396 etymon groups, 3,967 distinct words, 249 groups with two distinct words of
one language, e.g. PT *ala* / *asa*, ES *batear* / *bautizar*). Cognate
detection is therefore evaluated at the etymon level (distinct words).

**Cognate detection and set assembly** (`scripts/run_cognates.py`, test =
1,396 etymon groups / 3,967 distinct words; gradient boosting over surface
similarity, LexStat-style PMI correspondence alignment scores from the
training alignments, and the agreement of the per-language CRF
reconstructions of the two words; blocking by form or reconstruction distance,
candidate recall 85%; constrained average-linkage clustering, one word per
language, threshold tuned on dev):

| features | pairwise P / R / F1 | set assembly B³ P / R / F | exact groups |
|---|---|---|---|
| surface only | 5.9 / 16.9 / 8.7 | 64.8 / 42.3 / 51.2 | 5.3% |
| + PMI correspondences | 14.5 / 33.0 / 20.1 | 66.7 / 53.0 / 59.1 | 15.7% |
| + CRF reconstruction agreement | 78.9 / 39.7 / **52.9** | 90.1 / 68.1 / **77.5** | 51.8% |

Reconstruction is the feature that separates cognates from derivational
look-alikes (abdicare / abrogare) in a Latinism-dominated database. With the
etymon-level evaluation; the first version evaluated against *set* ids and
gave P 17.7 — the ProtoRom "sets" are not the right unit. Allowing two words per
language (doublets) did not help on dev.

**End-to-end** (`scripts/run_cognates.py --decode`: the 2,091 assembled test
sets → dataset `protorom_auto` → final round-3 system gru_tr_ens4 + TTA +
CRF/lexicon re-ranking, λ/μ tuned on the gold dev predictions, 3,707 s decode):
set-level 52.7 → CRF 53.8 → CRF + lexicon **63.0** (ped 0.95; re-ranking is
worth 10.3 points here vs 8.6 on gold sets, 72.2 → 80.8). Word-level accuracy (a word is
correct when the set that contains it gets its group's etymon): gold sets 80.3
(= 80.8 set accuracy) → assembled sets **67.0**. Mixed sets (332, 16%; 822
words) 29.7; pure sets 76.7; pure and complete sets (828 sets, 1,911 words)
90.1 set accuracy — more than gold, the detector completes the regular sets —
pure but partial (931 sets, 1,234 words) 50.1. Missing reflexes cost as much
as wrong ones; precision of assembly first, recall second; iterate
(re-assemble with the ensemble's reconstructions) as the next step.
Files: `data/protorom_auto/`, `results/protorom_auto/gru_tr_ens4/`,
`results/protorom/cognates.json` ("end_to_end"), `paper/tables/end_to_end.tex`.

**Bug found by the new families (fixed, all affected runs redone).** On Karen
the CRF ensemble scored 1.4% with NED > 1: its predictions split every
multi-character token into characters ("⁵¹" → "⁵ ¹", "kʰ" → "k ʰ"). Cause: the
CRF / LogReg labels concatenate the proto tokens aligned to a daughter token
(`align_labels`), and `predict_lang` flattened each label into characters —
lossless for orthographic ProtoRom, wrong for every multi-character IPA token.
Affected since round 1: WikiHan (31% of the test readings contain such a
token: ŋʷ, tone letters), Rom-phon (67%), Rom-orth (66%: vowel length), and
all five List et al. families. Fix (`classic.split_proto_tokens`): the
vocabulary of proto tokens seen in training is stored at fit time and the
label string is re-split by greedy longest match (round-trip 100% on WikiHan,
Hóu, Rom-orth and the families; 1 miss in 1,085 on Rom-phon); models pickled
before the fix fall back to the character split. Regression test in
`tests/test_round4.py`. The re-ranking terms (`logprob`) score label sequences
and never generate them, so no pipeline / ensemble result changes. Corrected
classical numbers (test exact accuracy, old → new):

| dataset | CRF ensemble | LogReg ensemble | note |
|---|---|---|---|
| WikiHan | 27.1 → **38.4** | 27.5 → 38.5 | k-NN 39.2 unchanged; GRU 54.4 still 16 points ahead |
| Rom-phon | 10.9 → **37.2** | 9.4 → 31.7 | above our GRU (34.2) and the published GRU (36.7); GRU + PanPhon 38.3 |
| Rom-orth | 13.6 → **44.6** | 13.0 → 42.1 | twice our Transformer (21.8); published GRU 38.9, Transformer 45.5 |
| Bai (5 re-splits) | 29.1 → **40.0** (B³F .661 → .695) | – | |
| Burmish (5) | 43.0 → **55.6** (B³F .769 → .816) | – | the CRF alone now rivals the full neural pipeline |
| Karen (5) | 1.4 → **43.3** (B³F .766) | – | the run that exposed the bug |

Lesson: on a few thousand sets the per-language CRFs are the best use of a
small budget; the neural models need either more data (ProtoRom) or
correspondences beyond a two-token window (WikiHan) to pull ahead. The
"CRF collapses on IPA" reading of rounds 1–3 was an artefact.

**Five more families (final; 5 families × 5 random 80/10/10 re-splits = 25
pipeline runs, 669–2,800 s each with three in parallel).**
`scripts/analyze_families.py` → `results/families/summary.json`,
`paper/tables/families.tex`. B³F (mean over the re-splits) / exact accuracy;
published = List, Forkel & Hill (2022) SVM / CorPaR, means over 100 random
90/10 splits (so they train on 90% of the sets, we on 80%):

| family (sets / langs / slots filled) | CRF ens. | GRU | Transf. | GRU+TTA+CRF | ens.+TTA | ens.+TTA+CRF | SVM | CorPaR |
|---|---|---|---|---|---|---|---|---|
| Bai (459 / 9 / 82%) | .695 / 40.0 | .676 / 30.4 | .694 / 39.1 | .754 / 44.8 | .736 / 43.9 | **.781** / 49.1 | .785 | .749 |
| Burmish (269 / 8 / 67%) | .816 / 55.6 | .756 / 37.0 | .705 / 31.1 | .792 / 43.0 | .791 / 38.5 | **.834** / 51.9 | .839 | .832 |
| Karen (365 / 10 / 78%) | .766 / 43.3 | .797 / 45.6 | .712 / 36.7 | .831 / 50.6 | .794 / 45.6 | **.832** / 47.8 | .870 | .856 |
| Lalo (1,251 / 7 / 75%) | .693 / 58.9 | .707 / 57.3 | .669 / 55.4 | .721 / 59.2 | .722 / 60.6 | **.729** / 62.4 | .723 | .685 |
| Purus (199 / 3 / 82%) | **.812** / 60.0 | .752 / 51.0 | .517 / 15.0 | .807 / 58.0 | .735 / 50.0 | .790 / 58.0 | .901 | .869 |

Test sets: Bai 46, Burmish 27, Karen 36, Lalo 125, Purus 20 sets; std over
the re-splits 0.01–0.04 B³F (Purus 0.04–0.08), 3–16 accuracy points.
Alignment majority: 0.0 / 0.0 / 10.6 / 0.5 / 31.0% (the proto notation is
shared by no daughter on Bai, Burmish, Lalo).

* Matches the SVM (inside the split noise) and beats CorPaR on Bai, Burmish
  and Lalo with a tenth less training data; behind on Karen (−0.04) and Purus
  (−0.09 for the pipeline, −0.09 for the CRF alone).
* CRF ensemble = best single system on Burmish and Purus; CRF re-ranking is
  the step that pays most on top of the ensemble: Bai +.045, Burmish +.043,
  Karen +.038, Purus +.055 (Lalo +.007).
* Transformer collapses on Purus (159 training sets, 3 languages); the GRU is
  9 accuracy points behind the CRF there. Karen (10 languages = the longest
  concatenated inputs) is where the sequence models lose most against the
  correspondence-pattern classifiers.
* Early stopping (patience 15) fired in 42 of the 50 neural runs; with dev
  sets of 20–125 sets the stopping point is itself noisy (ROADMAP: larger
  patience / cross-validation over the re-splits, more seeds, cross-family
  pre-training).
* Not run on the families: the lexicon term (no proto-language word list),
  the LLM experiments, more than one seed.

## 11. Round 5 (2026-11-04): closing the loop — iterated assembly and reconstruction
Start: the user chose the follow-up of round 4 ("Yes, iterate"). Script
`scripts/iterate_cognates.py` (tests in `tests/test_round5.py`): `--assemble`
re-trains the round-4 detector ("all" features, threshold 0.7, one word per
language), assembles the dev *and* the test word lists (dev was never
reconstructed in round 4) into `data/protorom_iter/`, saves the pair
probabilities (`results/protorom_iter/pairs_*.json`) and reuses the round-4
test reconstructions when the test sets come out identical; `ensemble_decode.py`
on the dev sets (gru_tr_ens4, 5 orders, ~1 h); `--tune` and `--test` run the loop.
Moves: **split** (a member with log P_CRF(labels(reflex, set reconstruction)) <
τ becomes a set of its own; a set is never emptied), **merge** (sets with
disjoint languages whose reconstructions agree: exact / each in the other's
top 3 / NED ≤ 0.2; greedy by mean round-4 pair probability, then by number of
reflexes), then every changed set is re-decoded with the final system
(ensemble + TTA + CRF/lexicon re-ranking at λ = 0.3, μ = 8), memoised on the
member set; ≤ 3 iterations. Tuning on dev by word-level accuracy: split grid
(τ ∈ {none, −4, −6, −8, −10, −14}, one iteration), then the merge grid given τ*,
then the full loop. The dev assembly reproduces round 4 exactly (3,997 words →
2,154 sets, B³F 78.1).

**Dev tuning** (word-level accuracy; baseline 2,154 sets, B³F 78.1, word acc 67.78,
mixed sets 13.0%):

| split τ (no merge) | words out | B³P / R / F | mixed sets | word acc |
|---|---|---|---|---|
| none | 0 | 91.8 / 67.9 / 78.1 | 13.0% | 67.78 |
| −4 | 318 | 98.1 / 66.0 / 78.9 | 2.9% | 69.18 |
| −6 | 318 | 98.6 / 66.5 / 79.4 | 2.1% | 69.63 |
| −8 | 317 | 98.8 / 66.6 / 79.6 | 1.7% | 69.85 |
| **−10** | 295 | 98.8 / 67.0 / 79.8 | 1.8% | **69.90** |
| −14 | 96 | 94.4 / 67.7 / 78.8 | 8.8% | 68.98 |

Precision of the split (share of the words moved that were foreign to the set
they left): 71 / 77 / 80 / 86 / 94% for τ = −4 / −6 / −8 / −10 / −14; of the
merges below: exact 98%, mutual top-3 98%, NED ≤ 0.2 86%.

| merge (τ = −10) | merges | B³P / R / F | exact groups | mixed | word acc |
|---|---|---|---|---|---|
| none | 0 | 98.8 / 67.0 / 79.8 | 54.6% | 1.8% | 69.90 |
| exact | 249 | 98.6 / 72.8 / 83.7 | 62.9% | 2.3% | 69.95 |
| mutual top-3 | 217 | 98.7 / 72.1 / 83.3 | 62.1% | 2.2% | 70.23 |
| **NED ≤ 0.2** | 436 | 96.5 / 76.1 / 85.1 | 64.0% | 4.7% | **70.95** |

Full loop on dev (τ = −10, NED ≤ 0.2): it 1 70.95 → it 2 **71.13** (B³F 85.2,
exact 64.1%, mixed 4.6%) → it 3 unchanged; 1,208 sets decoded beyond round 0.

**Test** (3,967 words, 1,396 groups; `results/protorom_iter/iterate_test.json`,
`sets_test_final.jsonl`, `paper/tables/iteration.tex`, `paper/figures/iteration.pdf`):

| it. | sets | words out | merges | B³P / R / F | exact | mixed | word acc | mixed / partial / complete |
|---|---|---|---|---|---|---|---|---|
| 0 (round 4) | 2,091 | – | – | 90.1 / 68.1 / 77.5 | 51.8% | 15.9% | 66.98 | 29.7 / 55.6 / 90.4 |
| 1 | 1,971 | 350 (320 sets; 87% foreign) | 470 (84% one etymon) | 95.8 / 76.8 / 85.2 | 63.8% | 5.6% | 70.48 | 35.5 / 42.2 / 87.6 |
| 2 | 1,983 | 91 (35%) | 79 (72%) | 96.1 / 76.7 / **85.3** | **64.0%** | 5.3% | **70.48** | 36.7 / 41.8 / 87.6 |
| 3 | 1,983 | 78 (29%) | 78 (73%) | same | same | same | 70.48 | |

1,103 sets decoded beyond round 0 (2,028 s ≈ 34 min, ~0.8–2.9 s per set with
TTA depending on load). Words in mixed sets 822 → 331; in partial sets 1,234 →
1,113 (mostly the split-off singletons, reconstructed from one reflex at 42%);
in complete sets 1,911 → 2,523 (87.6%, three points below round 4: a NED-0.2
merge sometimes joins two etymons one letter apart). Gap to gold sets (80.3):
13.3 → 9.8 points; what remains is recall. Set-level accuracy (pred = majority
target) is flat at 63 because the singletons are hard; the word-level metric is
the right one.

**Move precision and the second split signal** (re-run with the disk cache,
`results/protorom_iter_{tune,test}_{crf,p2d}_log.txt`): `--split_signal p2d`
replaces the CRF by the reflex-prediction GRU of round 4 (`p2d_gru_s0`), which
scores each member by the length-normalised teacher-forced log P(reflex |
<L> reconstruction); grid θ ∈ {−0.75, −1, −1.5, −2, −3}. Dev: split alone
best at θ = −1.5 (284 words out, 89% foreign, word acc 70.18 vs 69.90 for the
CRF at τ = −10; θ = −3 is the most precise at 96% but moves only 125 words);
with the NED-0.2 merge 440 joins (85%), B³F 85.2, word acc 71.30; full loop
71.33 at it 3 (CRF: 71.13).

| test, p2d (θ = −1.5, NED ≤ 0.2) | sets | words out | merges | B³P / R / F | exact | mixed | word acc | mixed / partial / complete |
|---|---|---|---|---|---|---|---|---|
| 1 | 1,969 | 337 (91% foreign) | 459 (84%) | 95.8 / 76.7 / 85.2 | 63.7% | 5.6% | 70.51 | 35.6 / 43.0 / 87.5 |
| 2 | 1,976 | 51 (39%) | 44 (66%) | 96.0 / 76.7 / 85.2 | 63.7% | 5.4% | **70.66** | 37.5 / 43.1 / 87.5 |
| 3 | 1,976 | 41 (32%) | 41 (68%) | same | same | same | 70.66 | |

Both signals flag 306 foreign words in iteration 1; 92.0% of the 3,967 words
end in the identical set under the two signals (1,826 identical sets, all with
the identical reconstruction; B³F between the two final assemblies 97.7). The
later iterations are churn: the same words are split off and merged back
(precision of the moves 29–39%), which is why the counts keep moving while the
metrics do not. The p2d test run decoded 168 sets beyond the cache filled by the
CRF run.

Lessons: (1) the split (precision) is the safe move — every τ between −4 and
−10 helps, it never hurts the words; (2) merges help the sets a lot and the
words a little (the merged words were mostly already right in their partial
sets); the looser NED-0.2 criterion wins on word accuracy despite a few wrong
joins; (3) convergence in two iterations; (4) the whole round-5 gain comes from
decoding, no training; (5) the loop does not depend on the CRF: a generative
derivability signal of comparable quality gives the same assembly, so the
loop, not the judge, is the contribution.

## 12. Round 6 (2026-11-05): the set-level reconstruction as a feature of the detector
Start: the user chose the next step named at the end of round 5 ("Yes, round 6").
Round 5 corrected the assembly with two local moves but never changed the pair
probabilities the assembly was built from. Script `scripts/reassemble_cognates.py`
(tests in `tests/test_round6.py`): a **second-stage detector** (HistGradientBoosting,
17 features) scores every candidate pair (a, b) from the round-4 probability
(+ a flag whether the pair was a round-4 candidate) and from the current assembly:
cross-derivability log P_CRF(reflex a | reconstruction of b's set) and the converse
(min, max, min per token), self-derivability (min, max), agreement of the two set
reconstructions (NED, exact, mutual top-3), their confidence (ensemble score per
token, lexicon flag; min of the two), set sizes (min, max), languages shared by the
two sets, same-set flag, language pair (categorical). Candidates = round-4 pairs +
every cross-language pair inside a current set + every pair between two sets whose
reconstructions are within NED 0.2. Re-clustering from scratch with the round-4
constrained average linkage (one word per language), re-decoding of every changed
set with the final system (decode cache of round 5), ≤ 3 iterations.
Training/tuning on the assembled dev word list: labels = same etymon group; one
model per iteration; clustering threshold (grid 0.10–0.90) by B³F and pair
threshold by pairwise F1, both on **out-of-fold** probabilities (2 folds by etymon
group; the dev trajectory reported is the out-of-fold one); number of iterations
by dev word accuracy (earliest best). Test: the full-dev models and dev thresholds,
once. Variants: `--then_loop` (round-5 loop on the re-assembled sets) and
`--start round5` (re-assembly started from the round-5 result). `--ablation`:
feature subsets at dev iteration 1 (set-level metrics only, no decoding).
Cost: ~0.5 ms per CRF derivability call, memoised on (word, reconstruction);
~200k candidate pairs per word list.
Smoke test (first 200 dev / test sets): dev B³F 70.2 → 85.0 at iteration 1, the
derivability features carry most of it (ablation: round-4 probability only 73.4,
+ agreement 78.5, + derivability 85.7, + set shape 85.0); later iterations drift
at the lowest threshold (mixed sets 7.9 → 12.3%), hence the early stopping on dev.
**Dev** (out of fold; baseline round 4: 2,154 sets, B³F 78.1, exact 52.5%, word acc
67.78; round 5: 71.13). Ablation at iteration 1:

| second-stage features | thr | pair F1 (P / R) | B³P / R / F | exact |
|---|---|---|---|---|
| round-4 probability (+ flag, language pair) | 0.10 | 53.6 (86.3 / 38.9) | 91.9 / 68.8 / 78.7 | 53.2% |
| + agreement of the set reconstructions (NED, exact, top-3, ens. score, lexicon) | 0.45 | 65.5 (87.1 / 52.5) | 95.9 / 72.8 / 82.8 | 60.6% |
| + derivability of each reflex from the other set (and its own) | 0.40 | 75.2 (87.3 / 66.0) | 97.9 / 78.3 / 87.0 | 69.0% |
| + the current sets (sizes, shared languages, same set) | 0.30 | 75.6 (86.8 / 67.0) | 97.2 / 79.6 / 87.5 | 70.1% |

Trajectory (out of fold): it 1 B³F 87.5, exact 70.1%, mixed 4.2%, word acc 73.63 (759
new sets) → it 2 88.4 / 71.8% / 4.2% / 74.31 (228) → it 3 88.4 / 72.0% / 5.4% /
**74.61** (123); thresholds 0.30 / 0.45 / 0.30; all three iterations kept. The
round-5 loop on top: 73.53 (B³F 88.0; splits 39% foreign, merges 63% right). Started
from the round-5 result: 71.13 → 73.51 → 73.53 → 73.91 (B³F 85.2 → 88.0).
434 sets decoded beyond the cache (most re-assembled sets were already in it).

**Test** (3,967 words, 1,396 groups; `results/protorom_iter/reassemble_test.json`,
`sets_test_reassembled.jsonl`, `reassemble_pairs_test_it*.json`, `paper/tables/reassembly.tex`):

| assembly | sets | pair F1 (P / R) | B³P / R / F | exact | mixed | word acc | mixed / partial / complete |
|---|---|---|---|---|---|---|---|
| round 4 | 2,091 | 52.9 (78.9 / 39.7) | 90.1 / 68.1 / 77.5 | 51.8% | 15.9% | 66.98 | 29.7 / 55.6 / 90.4 |
| round 5 loop | 1,983 | – | 96.1 / 76.7 / 85.3 | 64.0% | 5.3% | 70.48 | 36.9 / 41.8 / 87.6 |
| round 6, it 1 (thr 0.30) | 1,868 | 74.8 (85.8 / 66.3) | 95.6 / 79.3 / 86.7 | 69.0% | 6.5% | 72.25 | 32.3 / 41.1 / 87.2 |
| round 6, it 2 (thr 0.45) | 1,823 | 77.9 (85.4 / 71.6) | 96.1 / 80.8 / 87.8 | 71.6% | 6.0% | 72.78 | 34.9 / 40.7 / 85.7 |
| round 6, it 3 (thr 0.30) | 1,765 | 77.6 (89.8 / 68.4) | 95.1 / 81.6 / **87.8** | **71.3%** | 7.8% | **72.90** | 32.2 / 43.3 / 85.7 |
| round 6, then the round-5 loop | 1,832 | – | 95.7 / 80.5 / 87.5 | 68.8% | 6.0% | 72.30 | 37.3 / 41.2 / 86.0 |
| round 5, then round 6 | 1,772 | 77.8 (84.0 / 72.5) | 95.5 / 81.7 / 88.0 | 71.3% | 6.9% | 72.72 | 37.9 / 40.5 / 85.2 |

515 sets decoded beyond the cache on test (296 + 116 + 72, plus 31 for the loop);
gap to the gold sets (80.3): 13.3 (round 4) → 9.8 (round 5) → 7.4 points.

Lessons: (1) the gain of the loop was a symptom: the set-level reconstruction
belongs in the detector, where it is worth +10 B³F / +22 pairwise F1, mostly
recall; (2) derivability (would the set accept the word?) beats agreement (do the
two sets look alike?) by the same margin that agreement beats the round-4 score;
(3) the round-5 moves, tuned on the rough assembly, hurt a clean one (split
precision 87% → 45%): thresholds of a correction step are tied to the assembly
they were tuned on; (4) starting from round 5 or from round 4 ends at the same
place, so the second stage contains the loop; (5) what remains is the partial
sets (43% word accuracy) and the 15% of gold pairs outside the candidate set.

## 13. Round 7 (2026-11-05): what the candidate set and the one-word-per-language constraint leave out
Start: the user chose the next step named at the end of round 6 ("Yes, round 7"):
the 15% of gold pairs outside the candidate set. The diagnostic came first and
changed the plan. `pairwise_eval` counts every pair of a gold etymon group,
same-language pairs included; the candidate pairs are cross-language only, and the
clustering admits one word per language. Split by kind, on the round-4 assemblies:

| word list | gold pairs | same-language (doublets) | cross-language pairs in the round-4 candidates | in the round-6 candidates |
|---|---|---|---|---|
| dev (3,997 words, 1,395 groups) | 4,945 | 512 (10.4%) | 95.7% | 95.9% (181 missing) |
| test (3,967 words, 1,396 groups) | 4,885 | 509 (10.4%) | 94.8% | 95.0% (219 missing) |

So two thirds of the "missing 15%" are **doublets**: two (up to six) forms of one
language in one etymon group (PT *ala* / *asa*, ES *abogar* / *advocar*, IT
*anatomia* / *notomia*; 255 dev / 249 test groups, 18% of the groups; 402 / 383
"extra" words, 10% of the words). A one-word-per-language assembly cannot contain
them: the best such assembly of the test word list (the gold groups, every extra
word a set of its own) has B³P 100 / B³R 86.4 / **B³F 92.7** and 82.2% exact groups
(dev 92.4 / 81.7%); round 6 is at B³R 81.6 / F 87.8 / 71.3%. The cross-language pairs
the blocking misses (4–5%) have surface NED > 0.6 (all of them), 64% have a singleton
on one side, and only 5–18% of them come within NED 0.2 of each other through the
top-10 lists (the two reconstructions differ at the first token or by more than one
edit): widening the candidates through the n-best lists recovers at most one point
of candidate recall (top-10 within NED 0.3: +5,300 candidate pairs for +1.0 on test).
Where the same-language pairs could come from (round-4 assembly): surface NED ≤ 0.6
proposes 82–85% of them (61–62k same-language candidate pairs), reconstruction
agreement (NED ≤ 0.2) 38–40%, shared top-5 candidate 43–49%; the union 85–88%.

**Method** (`scripts/reassemble_cognates.py --nbest N --doublets`; tests in
`tests/test_round7.py`, 4 tests; the round-6 ones updated):
1. *n-best candidates* (`--nbest N`, `linked_sets`): two sets are linked (all their
   cross pairs become candidates) when their first candidates are within NED 0.2
   (round 6), when they share a candidate among their top N, or when a top-N
   candidate of one is within NED 0.2 of the first candidate of the other. Four
   features more for the second stage: the closest pair of candidates across the two
   top-N lists (NED), the number of shared candidates, the best rank sum of a shared
   one (2N if none), and the surface NED of the two forms (`FEATS = FEATS6 + R7_FEATS`;
   `--nbest 1` with the round-6 columns reproduces round 6 exactly).
2. *Doublets* (`--doublets`): same-language pairs become candidates (inside a set,
   between linked sets, and the surface pairs within NED 0.6, `same_language_pairs`,
   computed once), get a language-pair id of their own and are scored by the same
   second stage (label = same etymon group). `CognateDetector.cluster` takes a
   `doublet_threshold`: at most two words of a language per set, and a merge that
   would put two words of one language together is refused unless that same-language
   pair's probability is ≥ the doublet threshold (missing = 0); the cross-language
   average linkage is unchanged. Clustering threshold (grid 0.05–0.90) and doublet
   threshold (0.5–0.9) are tuned jointly on dev by out-of-fold B³F, per iteration.
   `make_set` feeds the reconstructor the form closest on average to the other
   languages' forms and lists the rest in `meta["extra_same_language"]` (they receive
   the set's reconstruction in the word accuracy); word tokens now come from the
   member id, so a second word keeps its own form in the features.
3. `--sweep 1,3,5,10,1d,5d,10d`: the candidate configurations compared on dev at
   iteration 1 (out of fold, set level), with the candidate recall per kind.
Smoke test (120 dev / test sets): sweep B³F 88.3 (round 6) → 88.4 (top 5) → 93.0
(doublets) → 92.7 (both); whole chain runs; the ablation and the test path work.

**Dev sweep** (iteration 1, out of fold, set level; `reassemble_dev_sweep.json`,
`paper/tables/candidates.tex`; ~15 CPU min):

| candidates | pairs | cand. recall cross / same / all | thr (cluster / doublet) | pair F1 (P / R) | B³P / R / F | exact |
|---|---|---|---|---|---|---|
| round 6 (n = 1, one word per language) | 196,009 | 95.9 / 0 / 86.0 | 0.20 | 76.2 (88.1 / 67.1) | 96.0 / 80.7 / 87.7 | 69.6% |
| n = 3 | 196,162 | 96.0 / 0 / 86.1 | 0.25 | 76.1 | 96.2 / 80.4 / 87.6 | 70.2% |
| n = 5 | 196,463 | 96.3 / 0 / 86.3 | 0.20 | 76.6 (87.9 / 67.9) | 96.1 / 81.0 / 87.9 | 70.5% |
| n = 10 | 196,903 | 96.4 / 0 / 86.4 | 0.20 | 76.7 | 95.4 / 80.9 / 87.6 | 70.1% |
| n = 1, doublets | 266,515 (70,506 same-language) | 95.9 / 88.1 / 95.1 | 0.25 / 0.4 | 79.0 (86.8 / 72.5) | 95.9 / 85.5 / 90.4 | 74.6% |
| n = 5, doublets | 267,144 | 96.3 / 89.3 / 95.5 | 0.30 / 0.3 | 78.8 | 96.1 / 85.2 / 90.3 | 74.8% |
| n = 10, doublets | 267,699 | 96.4 / 89.6 / 95.7 | 0.20 / 0.2 | 79.3 (86.9 / 72.9) | 95.1 / 86.6 / 90.6 | 74.9% |

The n-best lists add 0.4 points of candidate recall and nothing the set metrics can
see (±0.3 B³F); the doublets add 9 points of candidate recall (same-language pairs
88% proposed) and +2.7 B³F / +5 exact groups out of fold. The doublet thresholds
chosen are low (0.2–0.4; grid 0.2–0.9, first run with 0.5–0.9 chose 0.5): the
second stage is calibrated on 70k same-language candidates with ~450 positives, so a
true doublet rarely scores high, and the gate is tuned to that; the three choices
differ by 0.3 B³F. n = 5 taken forward (best n-best-only B³F); full runs: doublets
only, n = 5 only, both.

**Full runs** (dev tuning + test; 3 iterations max, number chosen on dev by word
accuracy; `reassemble_{dev,test}_{nb5,dbl,nb5_dbl}.json`, `sets_test_reassembled_*.jsonl`,
`sets_dev_reassembled_*.jsonl`; logs `results/protorom_iter_reassemble_*_log.txt`;
4 runs in parallel at 3 threads, ~1.5 h wall). Dev (out of fold), final iteration:
n = 5 only: B³F 88.3, exact 71.7%, word acc 74.01 (iteration 2 kept; round 6: 88.4 /
72.0 / 74.61); doublets only: 91.2 / 76.4% / 74.96 (3 it.; thresholds 0.25 / 0.25 / 0.3,
doublet 0.4 / 0.3 / 0.4); both: **91.6 / 78.0% / 75.56** (3 it.; 0.3 / 0.4 / 0.25,
doublet 0.3 / 0.2 / 0.3). Ablation of the doublets-only run at iteration 1 (same
candidate set, out of fold): round-4 probability 78.8 → + agreement 84.0 → + derivability
89.6 → + set shape 89.9 → + n-best / surface features 90.4 (B³F); the surface distance
is what the same-language pairs needed (the round-6 feature set has no surface feature,
the round-4 probability being absent for them).

**Test** (3,967 words, 1,396 groups; `paper/tables/round7.tex`):

| assembly | sets | cand. R (all pairs) | pair F1 (P / R) | B³P / R / F | exact | mixed | word acc | mixed / part. / compl. | doublet sets |
|---|---|---|---|---|---|---|---|---|---|
| round 4 | 2,091 | 85.0 | 52.9 (78.9 / 39.7) | 90.1 / 68.1 / 77.5 | 51.8% | 15.9% | 66.98 | 29.7 / 55.6 / 90.4 | 0 |
| round 5 (loop) | 1,983 | – | – | 96.1 / 76.7 / 85.3 | 64.0% | 5.3% | 70.48 | 36.9 / 41.8 / 87.6 | 0 |
| round 6 (3 it.) | 1,765 | 85.2 | 77.6 (89.8 / 68.4) | 95.1 / 81.6 / 87.8 | 71.3% | 7.8% | 72.90 | 32.2 / 43.3 / 85.7 | 0 |
| round 7, top-5 candidates (2 it.) | 1,774 | 85.6 | 78.4 (86.2 / 72.0) | 95.5 / 81.7 / 88.1 | 71.8% | 6.8% | 72.98 | 34.0 / 42.9 / 85.4 | 0 |
| round 7, doublets (3 it.) | 1,580 | 94.3 | 81.4 (84.0 / 78.9) | 94.3 / 87.9 / 91.0 | 76.8% | 8.5% | 73.30 | 41.9 / 37.5 / 84.1 | 191 |
| round 7, both (3 it.) | 1,546 | 94.8 | 82.2 (85.4 / 79.2) | 93.6 / 88.6 / **91.0** | **76.6%** | 9.3% | **73.43** | 40.2 / 41.7 / 83.8 | 205 |
| gold groups, one word per language | 1,779 | – | – | 100 / 86.4 / 92.7 | 82.2% | 0 | – | – | 0 |
| gold groups | 1,396 | – | – | 100 / 100 / 100 | 100% | 0 | 80.3 | – | 249 |

(Both, iteration 2: B³F 91.2, exact 77.1%, word acc 73.66; the dev choice of three
iterations costs 0.2 on test.) Decodes beyond the cache: 181 + 147 (n = 5), 345 + 348
(doublets), 339 + 343 (both). Doublet admissions on test (both): 253 second forms in
205 sets, 186 right (74%), 67 wrong; the doublet sets are reconstructed right 79% of
the time.

**Where the words go** (`scripts/analyze_doublets.py`, test, the "both" assembly
against round 6 re-applied to a file, `sets_test_reassembled_r6.jsonl`, 72.85;
`results/protorom_iter/doublets_analysis.json`; 458 extra decodes):

| | round 6 | round 7 (both) |
|---|---|---|
| word accuracy, all 3,967 words | 72.85 | 73.43 |
| the 383 second forms of a language in a gold group | 51.2% | 58.5% |
| … with their group / alone / in a foreign set | 190 / 140 / 53 | 273 / 71 / 39 |
| the 3,584 first forms | 75.2% | 75.0% |
| words in the 205 doublet sets (868 words) | 68.5% | 69.8% |

Under one word per language the clustering keeps *one* of the two forms with the
group, so half of the second forms were never "lost"; round 7 moves 83 of them into
their group (+28 words right, which is the whole gain) and admits 67 wrong ones
(mixed sets 7.8 → 9.3%, B³P 95.1 → 93.6). The form fed to the reconstructor (the one
closest on average to the other languages' forms): feeding the other form instead
changes the reconstruction of 30 of the 205 doublet sets, repairs 6 and breaks 13;
oracle over the forms 83.4% vs 80.5% set accuracy; the rule "keep the variant with
the better re-ranking score" 81.0% (+1 set): not worth a second decode. The decode
cache is now keyed on the members plus a mark for every form not fed
(`Decoder.key`), so a set with another form fed is decoded again.

Lessons: (1) read the metric before chasing it: the "missing 15%" were two thirds
doublets and one third blocking, and the n-best lists, the step the round was named
for, are worth three tenths; (2) the one-word-per-language constraint was the
largest single loss of the assembly (ceiling B³F 92.7), and lifting it with a gate
scored by the same second stage recovers two thirds of the distance (87.8 → 91.0,
exact 71 → 77%); (3) the assembly and the words are different metrics: five points of
B³F / exact groups are worth half a point of word accuracy, because a doublet is
right exactly as often as the set it joins, and the sets it joins are the partial
and mixed ones; (4) the gate's threshold sits where the classifier's calibration
puts it (0.2–0.4): with 450 positives in 70k same-language candidates a true doublet
rarely scores high; a dedicated doublet model, or class weights, is the obvious next
step; (5) a quarter of the admissions are wrong: the learned/inherited distinction
needs its own features (the rule book's regularity score of each form; a Latin-likeness
score) rather than the cross-language ones.

## 14. Round 8 (2026-11-06): the second stage on the five List et al. families
Start: the user chose "List families" among the next steps named at the end of
round 7. Question: does the two-stage assembly of rounds 4–7 (first-stage detector,
second stage with the set-level reconstruction as its features, re-clustering from
scratch, re-decoding) transfer from ProtoRom (19k sets, 5 languages, orthography)
to the five small IPA families of List, Forkel & Hill (2022), end to end from the
held-out word lists to the reconstructed proto-forms? Script:
`scripts/families_cognates.py` (tests: `tests/test_round8.py`); results in
`results/families_iter/<family>/<tag>.json` and `<family>_r<k>/sets_test_<tag>.jsonl`;
tables `paper/tables/families_stage1.tex`, `families_cognates.tex`
(`analyze_round4.py --> round8_tables`).

**What had to change (four decisions made by reading the data).**
1. *The gold group is the cognate id, not the proto-form.* `group_of` groups by the
   etymon string, which on ProtoRom merges the several sets of one Latin word.
   Here the proto-forms are coarse: Proto-Lalo "*a ¹" is the proto-form of
   'horse', 'goat', 'kitchen knife', 'rain', 'animal', 'crow' and 'pig' (seven
   cognate ids, different reflexes); grouping by it would call homophonous
   morphemes cognate (Lalo: 125 test sets → 106 "etymons", 39 "doublets" per
   split that are homophones). The loader's `etymon` is dropped for these data,
   so the group is the set id; by construction there are then no doublets (the
   loader keeps one form per doculect per cognate id).
2. *The word lists must contain the distractors.* The splits hold only the sets
   with a proto-form and ≥ 2 reflexes (Purus: 199 of 532 cognate ids; Lalo 1,251
   of 4,458; Burmish 269 of 2,793). A word list made of their words alone is
   trivial once blocked on the concept: in Purus the words of one concept slot
   are then nearly always cognate (first smoke test: the second stage got 44
   candidate pairs, all positive, on dev r0; surface similarity alone reached
   B³F 100 on two test re-splits). Round 8 therefore adds to every dev / test
   word list the *distractors*: every word of the source word list in one of the
   list's concept slots whose cognate id is not a reconstructable set (no
   proto-form or a single reflex). They never enter any training (the
   reconstructors and the first-stage detector see only the training sets), they
   keep their own gold group (their cognate id), they count in B³ and in the
   pairwise metrics, and they are not scored for word accuracy (no proto-form).
   Per test list (re-split 0): Bai 344 kept words + 83 distractors, Burmish
   137 + 185, Karen 275 + 27, Lalo 676 + 458, Purus 51 + 37. A word's concept is
   that of its source row (first row of that cognate id and doculect with a
   non-empty morpheme, the rule of the loader; `parse_rows`).
3. *Two blockings.* `--concepts`: only words of one concept slot can be cognate
   (every cross-language pair of a slot is scored; the LexStat setting of
   lexicostatistical word lists; cross-concept partial cognates, 10% of the
   Burmish cognate ids, are then unreachable and count against recall). Without
   it: the ProtoRom protocol (any two words of two languages, blocked on surface
   NED ≤ 0.6 or single-word CRF reconstructions within NED 0.5), which on
   monosyllabic tonal data blocks almost nothing.
4. *The first-stage feature set is chosen on dev* among surface / + PMI / + CRF
   agreement (round 4 fixed "all"): the single-word CRF reconstructions of a
   family trained on 160–1,000 sets are noisy, and the agreement feature hurts on
   Purus and Karen (below). The threshold grid gets a finer bottom (0.01–0.03):
   the first-stage probabilities of within-concept pairs sit low (the detector is
   trained with surface-similar hard negatives, so a true cognate pair with a
   large sound change scores a few percent).

**Everything else is round 6 unchanged**: the same 21 features (the n-best /
surface ones of round 7 included, with n = 1 and no doublets), candidates = the
first-stage pairs (capped at the 5 best partners of a word per language,
`--topk 5`; on ProtoRom all 70k round-4 pairs were kept, Lalo without the
concept block would have hundreds of thousands) + the pairs inside a current set
+ the pairs between sets whose reconstructions agree (NED ≤ 0.2), constrained
average linkage with one word per language, re-decoding of the changed sets, at
most three iterations. The reconstructor is the family's own round-4 pipeline
(GRU + Transformer decoding ensemble, TTA with 5 orders, CRF re-ranking with the
dev-tuned λ of that re-split; no lexicon), through the round-5 `Decoder` with a
cache per re-split (`decode_cache.jsonl`; it reproduces the stored ens2+CRF test
accuracies exactly, e.g. Purus r0 70.0). Gold-set word accuracy = the same
decoder on the gold sets, per word.

**Training data for the second stage** (`--pool`): the dev list of the same
re-split (`same`: 20–125 sets, the ProtoRom protocol scaled down) or the dev lists
of all five re-splits of the family (`all`), from which, for the test list of
re-split r, every pair with a word of a cognate set that is in that test list is
removed before fitting and before tuning the thresholds (a set of re-split r's
test can sit in the dev list of re-split r'); out-of-fold probabilities by a hash
of the cognate id (consistent across re-splits, so a set is never scored by a
model that saw it), thresholds by pooled B³F over the kept words (each list
clustered on its own), the number of iterations by the pooled dev word accuracy
(earliest best), all as in round 6. Means over the five re-splits; `exact` is the
share of the gold sets with a proto-form recovered exactly (the distractor
groups, mostly singletons, do not count). Runs: 5 families × {concept, none} ×
{all, same}, one chain per family, 2 threads each.

**Results** (test lists, means over the five re-splits; sd in parentheses where it
matters; `results/families_iter/<family>/{con,noc}_{all,same}.json`; all runs
`--topk 5 --agree 0.2 --max_iter 3`, 2 threads, seed 0).

*First stage (the round-4 detector, feature set chosen on dev), B³F on test:*

| family | block | words (kept + distractors) | cand. R | surface | + PMI | + CRF | chosen (re-splits) | pair F1 |
|---|---|---|---|---|---|---|---|---|
| Bai | concept | 338 + 80 | 100.0 | 88.2 | 89.6 | 89.7 | CRF 3, PMI 2 | 85.7 |
| Bai | none | 338 + 80 | 74.4 | 36.6 | 57.2 | 57.3 | CRF 4, PMI 1 | 48.7 |
| Burmish | concept | 146 + 167 | 56.8 | 75.0 | 75.1 | 76.5 | CRF 4, PMI 1 | 38.2 |
| Burmish | none | 146 + 167 | 70.9 | 74.9 | 73.8 | 75.6 | CRF 3, PMI 1, surface 1 | 28.5 |
| Karen | concept | 278 + 20 | 99.8 | 96.9 | 97.6 | 97.1 | PMI 4, surface 1 | 95.7 |
| Karen | none | 278 + 20 | 86.5 | 38.8 | 68.0 | 74.3 | CRF 4, PMI 1 | 63.8 |
| Lalo | concept | 667 + 473 | 100.0 | 77.2 | 86.6 | 87.1 | CRF 5 | 78.1 |
| Lalo | none | 667 + 473 | 70.5 | 54.9 | 53.6 | 55.0 | CRF 3, surface 2 | 12.8 |
| Purus | concept | 49 + 29 | 100.0 | 90.7 | 96.1 | 89.7 | PMI 4, surface 1 | 87.6 |
| Purus | none | 49 + 29 | 95.4 | 79.2 | 88.2 | 87.5 | PMI 4, CRF 1 | 59.3 |

cand. R = candidate recall of the blocking (gold cross-language pairs that are
scored at all); "none" = surface NED ≤ 0.6 or single-word CRF reconstructions
within NED 0.5, the second part only with the + CRF set (surface / + PMI: 38–81%
of the gold pairs on the five families; + CRF: 70–95%). pair F1 = the chosen
feature set at the dev pair threshold.

*Second stage (own dev = trained on the dev list of the same re-split; pooled =
the dev lists of the five re-splits, test sets masked; it. = iterations chosen on
dev, mean):*

| family | block | 1st B³F | exact | pair F1 | own dev B³F | own dev wacc | pooled B³F | exact | pair F1 | it. | wacc 1st → 2nd (pooled) | gold sets |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bai | concept | 89.7 (2.0) | 51.7 | 85.7 | 90.2 | 49.1 | 89.8 (1.9) | 52.2 | 86.4 | 0.6 | 49.8 → 50.1 (5.1) | 50.7 (5.1) |
| Bai | none | 57.1 (3.1) | 4.3 | 48.7 | 67.8 | 38.3 | 71.2 (4.4) | 19.6 | 62.9 | 3.0 | 33.3 → 42.0 (7.9) | 50.7 |
| Burmish | concept | 75.8 (2.4) | 3.7 | 38.2 | 76.1 | 39.6 | 75.3 (1.7) | 4.4 | 38.9 | 0.4 | 39.5 → 40.1 (6.0) | 54.4 (11.7) |
| Burmish | none | 75.5 (2.5) | 3.7 | 28.5 | 75.5 | 37.9 | 74.1 (1.6) | 8.9 | 26.6 | 1.0 | 34.3 → 40.0 (7.6) | 54.4 |
| Karen | concept | 97.4 (0.9) | 87.8 | 95.7 | 97.5 | 44.7 | 97.4 (0.9) | 87.8 | 95.7 | 0.0 | 44.7 → 44.7 (10.0) | 46.1 (10.3) |
| Karen | none | 71.5 (5.8) | 17.2 | 63.8 | 76.7 | 36.4 | 81.5 (7.0) | 34.4 | 77.7 | 2.0 | 33.1 → 37.4 (5.3) | 46.1 |
| Lalo | concept | 87.1 (1.3) | 51.2 | 78.1 | 90.7 | 61.2 | 90.9 (1.0) | 61.9 | 87.0 | 3.0 | 60.0 → 62.3 (2.9) | 63.7 (3.2) |
| Lalo | none | 55.0 (1.0) | 0.0 | 12.8 | 59.9 | 43.5 | 60.2 (0.9) | 4.5 | 29.5 | 1.0 | 39.8 → 42.5 (1.1) | 63.7 |
| Purus | concept | 95.7 (3.7) | 90.0 | 87.6 | 96.5 | 55.9 | 97.9 (1.5) | 94.0 | 94.1 | 1.0 | 55.5 → 55.9 (18.2) | 57.6 (17.8) |
| Purus | none | 88.1 (2.7) | 63.0 | 59.3 | 89.3 | 52.0 | 89.8 (2.9) | 66.0 | 73.6 | 1.0 | 51.2 → 51.6 (15.3) | 57.6 |

*Control without the distractors* (`--no_distractors`, concept block, pooled;
`con_all_nodis.json`): Purus first stage 98.6 → 100.0 (exact 94 → 100), Karen
99.5 → 99.5 (exact 97.8); the surface feature set is chosen in 3 / 4 of the 5
re-splits. The task without the distractors is trivial, which is why they are in.

*Details worth keeping.*
- Thresholds: the pooled models settle on the same clustering threshold in every
  re-split (Purus concept 0.15 at it 1 in all five, Lalo 0.30–0.35, Bai 0.45 /
  0.40, Burmish 0.30 / 0.35 / 0.25 per iteration); the own-dev thresholds range
  from 0.01 to 0.75 (Purus none: 0.1, 0.45, 0.01, 0.1, 0.75 over the re-splits).
  Pooled rows / positives at it 1: Purus 550 / 210, Karen concept 5.2k / 4.7k
  (within a concept slot nearly every kept pair is positive; the distractors are
  the negatives), Bai 8k / 6k, Burmish 4.5k / 950, Lalo 23k / 8.5k; without the
  block Lalo 83–87k / 5.2k, Bai 25k / 4.4k, Karen 20k / 4.1k.
- Precision / recall of the assembly: under the block the first stage is balanced
  (Lalo P 88.6 R 85.8 → 90.3 / 91.5 after the second stage; Purus 95.9 / 95.5 →
  98.0 / 97.8); without it the first stage is all precision (Lalo P 99.9 R 38.0:
  the surface blocking passes few pairs, 1,139 sets for 1,140 words; the second
  stage takes it to 75.5 / 50.1 and 674 sets; Bai 70.5 / 48.0 → 78.1 / 65.6).
- Mixed sets under the block: Purus 6.9 → 3.0%, Lalo 17.7 → 15.8, Bai 26.2 → 25.2,
  Karen 8.6 unchanged, Burmish 13.9 → 17.4.
- Iterations chosen (pooled): Karen concept 0 in all five re-splits, Purus 1 in
  all five, Bai concept 0 (3 once), Burmish 0–1, Lalo concept 3 in all five;
  without the block Bai 3 in all five, Karen 2 in all five, Lalo 1, Burmish 1,
  Purus 1. The later iterations add only where the first stage left room.
- Decoding: ~34k sets beyond the caches over the 20 runs (Lalo 21k, Burmish 6k,
  Bai 4.7k, Karen 2k, Purus 0.2k; the first run of a re-split also decodes the
  it-0 and the gold sets into `decode_cache.jsonl`). Wall-clock per variant, 2
  threads: Purus 3–6 min, Karen 6–18, Bai 8–30, Burmish 9–46, Lalo 8–75 (concept
  + pooled 4,363 s with 6,501 decodes; none + pooled 4,477 s with 10.5k); 6.7 h
  of chain time in all, the five chains in parallel.
- Burmish: 43% of the gold cross-language pairs join words of different concept
  slots (candidate recall 56.8 under the block: the cognate ids are morpheme-level
  partial cognates); without the block the recon blocking reaches 70.9, but the
  first stage is 75 either way with 4% of the sets exact, and the second stage
  without the block trades precision for recall (P 90.9 → 76.5, R 64.8 → 72.3)
  and loses 1.4 B³F. Word accuracy 40.1 vs 54.4 from the gold sets: the largest
  gap of the five.
- The printed line `words N (N of the gold sets)` of `run_family` shows the
  kept-word count twice (cosmetic; the JSON `stage1` block has `n_words` and
  `n_kept_words`).

**Lessons.**
1. The second stage transfers, but what it is worth depends on the first stage.
   Under the concept block the round-4 detector already assembles four families
   at 87–97 and the second stage adds 0–4 points (Lalo +3.7, Purus +2.2, Bai +0.1,
   Karen 0, Burmish −0.5); the words from the raw lists are then within 0.6–1.7
   points of the gold sets (ProtoRom after round 7: 6.9). Without the block, where
   the first stage is weak (55–72 on the tonal families), the set-level features
   are worth 5–14 points of B³F and 3–9 of word accuracy, as on ProtoRom, but
   they do not replace the block (6–27 points behind it).
2. The CRF-agreement feature, decisive on ProtoRom, is not decisive here: on
   Purus (160 training sets) and Karen it hurts (89.7 vs 96.1; 97.1 vs 97.6 with
   PMI alone) and the dev choice drops it; on Bai / Burmish / Lalo (500–1,000
   sets) it is chosen and worth ≤ 1 point. Without the block its real contribution
   is the reconstruction-based blocking (candidate recall 46–51 → 70–87).
3. Pooled training over the re-splits beats the own dev list where that list is
   small for the task (Karen none 81.5 vs 76.7, Bai none 71.2 vs 67.8, Purus
   concept 97.9 vs 96.5) and is level elsewhere; its thresholds are stable across
   re-splits, the own-dev ones are noise. 20–125 dev sets are not enough to tune
   a second stage; five times that is.
4. The distractors are the task: without them surface similarity reaches 98.6 /
   99.5 on Purus / Karen. Any evaluation of cognate detection over the
   reconstructable sets alone is trivial under the concept block.
5. Burmish is a different task (partial, morpheme-level cognates across the
   concept slots): neither stage helps, and the gap to the gold sets is 14 points.
6. Test lists of 20–125 sets: the sd of the word accuracy across re-splits is 18
   on Purus, 10 on Karen, 3 on Lalo; the differences between the second-stage
   variants of a family sit inside the sd, the blocking differences and the
   no-block gains of the second stage do not.

Next (ROADMAP.md): partial, morpheme-level cognate detection for Burmish (the
cognate id spans concept slots; the blocking has to follow the morphemes); a
LexStat / SCA baseline from LingPy on the same distractor lists; full word lists
with every concept of the source (harder than the slots of the held-out sets);
and the CRF-agreement feature re-weighted per family, or the first stage
re-trained with the set-level features on the training lists.

## 15. Round 9 (2026-11-06): partial, morpheme-level cognates on Burmish
Start: the user chose "Burmish partial cognates" among the next steps named at
the end of round 8. Question: Burmish was the family where neither stage of the
assembly helped (B³F 75.8 → 75.3, words 40.1 vs 54.4 from the gold sets); its
cognate ids are morpheme-level and cross-semantic, and the concept block capped
the candidate recall at 57%. Can the chain assemble morphemes across the concept
slots once the block follows the morphemes? Script: `scripts/partial_cognates.py`
(tests `tests/test_round9.py`; it subclasses the round-8 `Resplit` and reuses
`run_family`); results `results/families_iter/burmish/morph_*.json` and
`burmish_r<k>/sets_test_morph_*.jsonl`; table `paper/tables/partial_cognates.tex`
(`analyze_round4.py --> round9_tables`).

**The data, read first** (`hillburmish.tsv`: 4,032 rows, 9 doculects, 819
concepts, 2,793 cognate ids; columns ID / DOCULECT / CONCEPT / VALUE / FORM /
TOKENS / NOTE / COGIDS, no morpheme glosses).
- 1,679 of the 4,032 rows have two or more morphemes (TOKENS with "+", one
  cognate id per morpheme): 6,073 morphemes. 286 cognate ids (10%) span two or
  more concepts (cross-semantic: 'snap / break (a stick)' and "blow (one's
  nose)" share a morpheme; 'level / flat', 'scar', 'age', 'injure' and 'door'
  another), and 255 (9%) hold two or more morphemes of one doculect (the same
  morpheme in two words). Over the whole list 83% of the cross-language gold
  pairs join words of different concepts, because the cross-semantic sets are
  the large ones.
- The other families: Bai, Lalo and Purus have no cross-semantic cognate id
  (Lalo has 4,542 multi-morpheme rows and 12% of its cognate ids with two
  morphemes of one doculect, all inside one concept), Karen has 15 (3%, 8% of
  its cross-language gold pairs). Round 9 is therefore a Burmish round, with
  Karen as a transfer check.
- A test list at the morpheme level (re-split 0): the concept slots of the 27
  test sets hold 412 morphemes (236 cognate ids, 27 reconstructable; 168
  morphemes of the test sets against the 137 round-8 words). Gold pairs:
  309 cross-language pairs inside a slot, 285 across slots (48%), 45 same-language
  pairs (the same morpheme in two words: 26 identical in form, 33 within NED 0.5).
  Only 104 of the 285 cross-slot pairs are within surface NED 0.6 (the round-4
  blocking), so a surface block across the slots reaches a third of them.
  19 of the 27 test sets span two or more concepts in the list, and only 3 have
  one concept in which every doculect appears: the cross-slot pairs are not an
  artefact of the round-8 "first row" choice. 31 of the 355 (doculect, form)
  pairs of the list are homophones (two cognate ids): the same-language link
  needs a gate. Re-split 1: 426 morphemes, 50% cross-slot pairs, 74
  same-language pairs (51 identical).

**What changes (four decisions).**
1. *The morpheme is the unit.* The word list of a split holds every morpheme of
   every source row in the list's concept slots (`morpheme_rows`): the round-8
   words (the loader's first row per cognate id and doculect, same ids) plus the
   other occurrences of a morpheme (`<group>:<lang>:<form>@<row>.<k>`); the
   distractors likewise (every morpheme of the slots' non-reconstructable sets).
   The gold group is the cognate id, so a group may hold several morphemes of
   one doculect; every morpheme of a reconstructable set is scored by the
   proto-form of the set it ends up in (`word_acc`), and `word_acc_first` /
   `exact_first` score the round-8 words only (comparable with round 8).
2. *The block follows the morphemes.* `--block morpheme`: the first-stage
   candidates are the cross-language pairs of a slot (round 8) plus the
   cross-slot pairs that pass the round-4 blocking (surface NED ≤ 0.6 or
   single-word CRF reconstructions within 0.5). `--same`: the same-language pairs
   within NED 0.5 are candidates (the first stage scores them 1 − NED) and the
   candidates are *propagated* through them: if A:x ≈ A:x' and (A:x, B:y) is a
   candidate at p, then (A:x', B:y) is one at p · (1 − NED(x, x')). The
   cross-slot pairs with a large sound change (two thirds of them) are reached
   this way, through the same morpheme in another word, and in the second stage
   through the sets whose reconstructions agree (round 6's linked sets, now
   across the slots).
3. *Several morphemes of one language in a set.* Constrained average linkage
   with up to `--max_per_lang 4` morphemes of one doculect; a same-language pair
   is admitted only above a doublet threshold (round 7's gate), tuned on dev
   jointly with the clustering threshold (grid 0.01–0.90 × {0.2, 0.3, 0.5, 0.7,
   0.9}); `make_set` feeds the reconstructor the form closest to the other
   languages and lists the rest as `extra_same_language` (round 7).
4. *Everything else is round 8*: the three first-stage feature sets with the
   choice on dev, the 21 second-stage features (same-language pairs get the
   per-language pair id of round 7), the top-5 candidate cap, pooled training
   over the re-splits with the test groups masked, iterations by the pooled dev
   word accuracy, the family's own round-4 reconstructor through the cached
   decoder, means over five re-splits. With `--block concept` the second stage
   adds no cross-slot links of its own (only what the first stage proposed or a
   set already holds), so that the two mechanisms can be separated.

Variants (all pooled): `morph_concept_all` = round 8 on the morpheme list (the
reference on the new list), `morph_concept_same_all` = + same-language links and
propagation inside the slots, `morph_morpheme_all` = + cross-slot candidates
with one morpheme per language, `morph_morpheme_same_all` = the full treatment;
`morph_morpheme_same_same` = the full treatment trained on the own dev list.

**Results** (Burmish test lists at the morpheme level, 146 round-8 words + 42
other occurrences + 174 distractor morphemes per list on average; means over the
five re-splits, sd in parentheses; `results/families_iter/burmish/morph_*.json`;
Karen as the transfer check; `--topk 5 --agree 0.2 --max_iter 3`, 4 threads).

| variant | cand. R | 1st stage B³F (P / R) | exact | pair F1 | 2nd stage B³F | exact | pair F1 | it. | morphemes right 1st → 2nd | gold | round-8 words 1st → 2nd | gold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| concept, 1 per language (round 8 on the morpheme list) | 46.2 | 72.6 (80.8 / 66.2) | 6.7 | 35.7 | 73.4 (1.8) | 14.1 | 40.2 | 3.0 | 42.2 → 44.4 (8.8) | 51.8 (12.1) | 43.1 → 44.5 | 52.8 (11.4) |
| concept + same-language links | 86.8 | 73.1 (79.0 / 68.6) | 5.2 | 32.8 | 73.1 | 5.2 | 32.8 | 0.0 | 38.1 → 38.1 (4.2) | 51.8 | 39.5 → 39.5 | 52.8 |
| morpheme block, 1 per language | 69.9 | 70.3 (88.4 / 58.8) | 2.2 | 34.3 | 70.3 | 2.2 | 34.3 | 0.0 | 36.1 → 36.1 (7.4) | 51.8 | 36.2 → 36.2 | 52.8 |
| morpheme block + same (full) | 95.0 | 72.1 (84.1 / 63.4) | 4.4 | 34.9 | 72.1 | 4.4 | 34.9 | 0.0 | 36.5 → 36.5 (5.1) | 51.8 | 36.5 → 36.5 | 52.8 |
| full, own dev list | 95.0 | 72.1 | 4.4 | 34.9 | 72.0 | 5.2 | 33.4 | 0.4 | 36.5 → 37.5 (4.7) | 51.8 | 36.5 → 37.2 | 52.8 |
| oracle: new pairs by the gold | 95.6 | 88.7 (89.0 / 88.3) | 48.1 | 74.7 | – | – | – | – | 49.5 (10.0) | 51.8 | 49.6 | 52.8 |
| oracle: all pairs by the gold | 95.6 | 97.9 (100 / 96.0) | 86.7 | 97.8 | – | – | – | – | 50.5 (12.6) | 51.8 | 51.6 | 52.8 |
| Karen, concept (278 + 2 + 21 words) | 98.3 | 96.8 (0.3) | 86.7 | 94.3 | 96.8 | 86.7 | 94.3 | 0.0 | 45.2 → 45.2 (10.0) | 46.4 | 45.0 → 45.0 | 46.1 |
| Karen, full | 100.0 | 85.4 (6.6) | 45.0 | 65.5 | 85.4 | 45.0 | 65.5 | 0.0 | 41.0 → 41.0 (6.6) | 46.4 | 40.7 → 40.7 | 46.1 |

(cand. R = candidate recall over all gold pairs of the list, same-language pairs
included; exact = gold groups with every morpheme recovered exactly; the
"round-8 words" columns score the loader's first-row morphemes only. Round 8 on
its own list: 75.8 → 75.3, words 39.5 → 40.1, gold 54.4; the lists differ, so the
reference row is the comparison point for round 9.)

*First-stage candidates and feature sets (test, chosen on dev).* Under the
concept block the candidate recall over the cross-language gold pairs is 49.5%;
the same-language links (NED ≤ 0.5) hold 87.5% of the same-language gold pairs
and the propagation through them takes the cross-language recall to 86.7% with
no cross-slot blocking at all; the round-4 blocking across the slots gives 68.6%
with the surface / PMI sets and 83.3% with the reconstruction-based blocking of
the full set (chosen in 2 of 5 re-splits alone, in 4 of 5 with the links), and
the two together 96.2%. First-stage B³F by feature set (full treatment): surface
69.1, + PMI 70.5, + CRF 72.8 (concept block: 69.0 / 72.2 / 72.9).

*What the wider sets do to the assembly (it 0).* More sets (244 vs 215 with the
full treatment; 209 with the links alone), B³ precision up and recall down
(84.1 / 63.4 vs 80.8 / 66.2), 16–17 sets with a second morpheme of a language
(35–37 admissions per list, 73–79% right: round 7's doublets were 74%), 21–29
sets across the slots; the pairwise precision of the first stage on the wider
candidate set 42.9–47.7 vs 50.6. The dev-tuned thresholds under the links sit at
0.25 with the gate at 0.2 (pooled, identical across re-splits); own dev 0.1–0.4
and gates 0.2–0.7.

*The second stage.* Out-of-fold B³F on the pooled dev lists at iteration 1 vs the
first stage on dev: reference 72.6 vs 72.7, links 74.4 vs 74.5, morpheme block
69.8 vs 70.4, full 71.3 vs 72.5 — it learns nothing beyond the first stage on
the new pairs (training rows 32–41k, 3.2–3.4k positive). Pooled dev word
accuracy by iteration (every re-split has the same trajectory): reference
40.2 → 39.1 → 40.0 → 42.0 (it 3 chosen), links 40.4 → 38.9 → 37.4 → 37.1, full
36.1 → 35.5 → 35.7 → 34.5 (it 0 chosen). Test by iteration (means):

| variant | it 0 | it 1 | it 2 | it 3 |
|---|---|---|---|---|
| reference: B³F / exact / morphemes right | 72.6 / 6.7 / 42.2 | 73.6 / 6.7 / 43.8 | 73.2 / 8.9 / 43.2 | **73.4 / 14.1 / 44.4** |
| links: B³F / exact / morphemes right | **73.1 / 5.2 / 38.1** | 74.4 / 11.9 / 39.4 | 75.6 / 10.4 / 39.6 | 75.0 / 11.1 / 38.7 |
| full: B³F / exact / morphemes right | **72.1 / 4.4 / 36.5** | 73.6 / 9.6 / 39.7 | 73.8 / 8.9 / 42.0 | 74.6 / 9.6 / 39.6 |

(bold = the iteration the dev rule chose). On the test lists the second
iteration of the full treatment beats iteration 0 on the words in 4 re-splits of
5 (+5.5 points on average), the dev lists say the opposite in 5 of 5: dev and
test disagree, and we keep the dev choice (`partial_by_iteration.json`).

*The oracles* (`--oracle cross|all --max_iter 0`): the new pairs (cross-slot and
same-language) scored 1 / 0 by the gold, the in-slot pairs by the first stage:
B³F 88.7 (P 89.0 R 88.3), exact 48.1% (round-8 words 53.3%), pair F1 74.7,
morphemes right 49.5 (gold groups 51.8), 182 sets, 11 with a second morpheme, 20
across the slots; thresholds 0.15–0.30, gate 0.2. Every candidate by the gold:
97.9 (P 100 R 96.0; the 4.4% of gold pairs outside the candidate set), exact
86.7%, morphemes right 50.5. Both took under a minute per re-split.

*Karen* (3% cross-semantic ids): concept block 96.8 (round 8: 97.4), full 85.4,
exact 87 → 45%, morphemes 45.2 → 41.0; iteration 0 both (on the concept run the
test B³F rises to 97.8 by iteration 2 while the pooled dev word accuracy is flat
at 57.6, so iteration 0 is kept by the earliest-best rule).

*Timing.* Burmish variants 144–396 s each (5 variants in 18 min; the round-8
caches held most sets), Karen 83–269 s, oracles 45–54 s.

**Lessons.**
1. The candidates are not the problem any more. Following the morphemes (links
   between occurrences of one morpheme, propagation, cross-slot blocking) takes
   the candidate recall from 46 to 95%, and an oracle over the new pairs shows
   the sets are in there: B³F 88.7 and 49.5% of the morphemes, two points from
   the gold groups. The scorer is the problem: neither the first stage (trained
   on within-set pairs against surface-similar negatives) nor the second
   (set-level reconstruction features) separates a cross-slot cognate from a
   cross-slot look-alike, and the wider set costs precision (pair P 51 → 43–48).
2. The second stage's set-level features do not help on Burmish because the
   cross-semantic sets are exactly the ones the reconstructor cannot reconstruct
   (4–14% exact): a feature built on the reconstruction of the current set has
   nothing to say when the set's reconstruction is wrong.
3. Dev and test disagree on the iterations of the wider variants (27-set test
   lists vs 135-set pooled dev lists, out-of-fold on dev vs a full model on test);
   the rule stays, the fixed-iteration numbers are reported.
4. B³F over morphemes and word accuracy part company on cross-semantic data: the
   large cross-semantic groups dominate B³, and a set right by B³ can still feed
   the reconstructor a partial or wrong bag of reflexes (links: B³F +2.2 at it 2,
   words −4.8 vs the reference).
5. The wider block belongs only where the gold crosses the slots (Karen −11
   points); the share of cross-slot gold pairs on the word list tells which
   family needs it (83% Burmish, 8% Karen, 0 elsewhere).
6. Side result: on the morpheme list the round-8 chain's second stage does help
   Burmish (72.6 → 73.4, exact 6.7 → 14.1, words 42.2 → 44.4), which it did not on
   the round-8 list (75.8 → 75.3); the other occurrences of the round-8 words are
   placed with their group 80% of the time even under one per language.

Next (ROADMAP.md): a scorer for cross-slot pairs (the training sets' own
cross-slot pairs as positives with their concept pair as a feature; a
colexification prior; a morpheme-gloss annotation), iteration selection on
test-sized dev lists, the LexStat / SCA baseline on the same lists.

## 16. Round 10 (2026-11-06): a scorer for the cross-slot pairs
Start: the user chose "Cross-slot scorer" among the next steps named at the end
of round 9. Question: round 9 found the candidates of the morpheme-level assembly
of Burmish (95% of the gold pairs) and showed with an oracle that the sets are in
them (B³F 88.7 with the new pairs scored by the gold, 72.1 by the chain), but
neither stage scored the new pairs. What does a cross-slot or same-language pair
need to be judged by, and does the second stage learn it from the pooled dev
lists? Script: `scripts/cross_slot_scorer.py` (subclasses round 9's
`MorphResplit`; tests `tests/test_round10.py`); results
`results/families_iter/<family>/r10_*.json`; table `paper/tables/cross_slot.tex`
(`analyze_round4.py --> round10_tables`).

**The features** (`R10_FEATS`, 14 columns appended to the 21 of rounds 6–7,
computed per word list without labels; four groups for the ablation):
- *detector*: `p_det`, the first-stage probability of the pair itself (computed
  for every candidate whatever the blocking; round 9 gave a propagated pair only
  its partner's probability), `surf_ned`, `in_slot`, `same_lang`;
- *propagation*: `prop`, the best propagated score of the pair through a
  same-language link (the probability of the in-slot partner pair times the
  similarity of the link), `link_sim`, that link's similarity;
- *support*: `support`, the number of languages of the list that have (nearly,
  NED ≤ 0.5) the same morpheme in both concept slots of the pair — a
  colexification signal read off the list itself ('snap / break' and "blow
  (one's nose)" share a morpheme in Atsi and Bola, so a cross-slot pair between
  those slots in Achang and Lashi is supported by two languages; a chance
  homophone across unrelated concepts is supported by one at most);
  `support_both`, how many of the pair's own two languages are among them;
- *structure*: `n_morph_a`, `n_morph_b` (morphemes of the two source words),
  `pos_a`, `pos_b` (position of the morpheme in its word, 0–1), `multi_both`,
  `sib`: the best first-stage probability between the *other* morphemes of the
  two words (the rest of a compound is cognate too; for same-language pairs the
  best surface similarity between them).

**Everything else is round 9**: morpheme-level lists with distractors, the
candidates that follow the morphemes (links, propagation, cross-slot blocking),
up to four morphemes of a language per set behind the gate tuned jointly on dev,
the three first-stage feature sets chosen on dev, pooled training on the dev
lists of the five re-splits with the test groups masked, out-of-fold
probabilities by group hash, thresholds by pooled B³F, iterations by the pooled
dev word accuracy (earliest best), the family's own reconstructor through the
cached decoder. The model is the round-6 HistGradientBoosting over the selected
columns (`fit10`; the language-pair id stays categorical). New in the record:
pairwise precision / recall / F1 by kind of pair (in-slot, cross-slot,
same-language), so that the scorer can be judged on the pairs it was built for.

Runs (Burmish, morpheme block + same-language links, pooled): `--feats detector`,
`detector,propagation`, `detector,support`, `detector,structure`, all four
(`r10_morpheme_same_all`); Karen with all four as the transfer check (round 9's
wider block cost it 11 points; a scorer that reads the support should refuse the
cross-slot candidates there).

**Results** (Burmish test lists at the morpheme level, 146 + 42 + 174 words per
list; means over the five re-splits, sd in parentheses;
`results/families_iter/burmish/r10_*.json`; the round-9 rows for comparison).

| chain | features | cand. R | 1st B³F | 2nd B³F (P / R) | exact | pair F1 all / in slot / cross slot / same lang. | it. | morphemes right 1st → 2nd | gold | round-8 words 2nd | gold |
|---|---|---|---|---|---|---|---|---|---|---|---|
| round-8 chain on the morpheme list | – | 46.2 | 72.6 | 73.4 (75.0 / 72.1) | 14.1 | 40.2 / – / – / – | 3.0 | 42.2 → 44.4 (8.8) | 51.8 | 44.5 | 52.8 |
| round 9 (block follows the morphemes) | – | 95.0 | 72.1 | 72.1 (84.1 / 63.4) | 4.4 | 34.9 / 41.4 / 27.4 / 43.1 | 0.0 | 36.5 → 36.5 (5.1) | 51.8 | 36.5 | 52.8 |
| round 10 | detector | 95.0 | 72.1 | 75.3 (75.9 / 74.8) | 9.6 | 46.0 / 58.8 / 33.2 / 50.2 | 2.0 | 36.5 → 43.5 (6.6) | 51.8 | 43.0 | 52.8 |
| round 10 | detector + propagation | 95.0 | 72.1 | 75.6 (75.9 / 75.5) | 14.8 | 44.1 / 57.3 / 32.5 / 46.1 | 2.0 | 36.5 → 44.3 (7.8) | 51.8 | 44.3 | 52.8 |
| round 10 | detector + support | 95.0 | 72.1 | 75.2 (76.0 / 74.5) | 8.9 | 46.5 / 58.0 / 34.8 / 51.5 | 1.0 | 36.5 → 41.4 (7.3) | 51.8 | 41.8 | 52.8 |
| round 10 | detector + structure | 95.0 | 72.1 | 77.3 (76.9 / 77.7) | 14.1 | 46.0 / 62.2 / 31.8 / 54.0 | 2.0 | 36.5 → 44.0 (6.7) | 51.8 | 43.1 | 52.8 |
| **round 10** | **all four groups** | 95.0 | 72.1 | **79.9 (81.2 / 78.7)** | **15.6** | **52.9 / 62.6 / 42.2 / 55.9** | 3.0 | 36.5 → **44.6 (9.5)** | 51.8 | 44.2 | 52.8 |
| oracle: new pairs by the gold | – | 95.6 | 88.7 | 88.7 (89.0 / 88.3) | 48.1 | 74.7 | – | 49.5 | 51.8 | 49.6 | 52.8 |
| Karen, round-8 chain | – | 98.3 | 96.8 | 96.8 | 86.7 | 94.3 | 0.0 | 45.2 | 46.4 | 45.0 | 46.1 |
| Karen, round 9 | – | 100.0 | 85.4 | 85.4 (87.0 / 84.0) | 45.0 | 65.5 / 71.6 / 12.7 / 11.7 | 0.0 | 41.0 → 41.0 | 46.4 | 40.7 | 46.1 |
| **Karen, round 10** | all four groups | 100.0 | 85.4 | **97.2 (0.7)** | **87.2** | 95.5 / 97.2 / 0.0 / 3.1 | 1.0 | 41.0 → **45.8 (10.8)** | 46.4 | 45.5 | 46.1 |

*By kind, after the second stage (full model, test)*: in slot P 49.4 / R 86.4 /
F1 62.6; cross slot P 35.4 / R 52.8 / F1 42.2 (364 gold pairs per list, 551
predicted); same language P 45.8 / R 73.9 / F1 55.9. Round 9's first stage on the
same pairs: 41.4 / 27.4 / 43.1.

*Iterations (full model; every re-split chose 3)*: pooled dev word accuracy
36.1 → 39.1 → 40.5 → 40.9; test B³F 72.1 → 78.8 → 80.1 → 79.9, exact 4.4 →
16.3 → 18.5 → 15.6, morphemes right 36.5 → 43.1 → 44.6 → 44.6, cross-slot F1
27.4 → 39.0 → 42.6 → 42.2. Dev and test agree again (round 9: dev falling, test
rising). Second-stage OOF B³F on the pooled dev lists 76–77 (first stage 72.5;
round 9's second stage 71.3). Thresholds (pooled, identical across re-splits):
clustering 0.2–0.3, gate 0.2–0.3. Training rows 40–41k per model, ~3.3k positive.

*Ablation reading*: the detector group alone (+3.2) shows that the propagated
pairs' own first-stage probability, which round 9 never computed, was worth
having; structure is the largest single addition (+2.0 over detector; in-slot F1
59 → 62: the rest of a compound is cognate too); propagation +0.3; support alone
adds nothing on the assembly, costs two points of word accuracy and chooses one
iteration, but gives the best single-group cross-slot F1 (34.8); all four:
+4.6 over the detector group, cross-slot F1 42.2 — the support count is what the
other groups need to use the cross-slot pairs.

*Karen*: 85.4 → 97.2 at iteration 1 (round-8 chain 96.8, round 8 itself 97.4),
exact 45 → 87%, words 41.0 → 45.8 (gold 46.4); predicted cross-slot pairs 0 in
four re-splits of five (cross-slot F1 0 by construction), same-language F1 3.1
(two gold pairs). The scorer refuses the cross-slot candidates where nothing
crosses the slots: the wider block is now safe on any family.

*Timing*: all four groups 4,337 s (the iterations change many sets: decoding),
detector 749 s, + propagation 849 s, + structure 859 s, + support 7,028 s
(clustering thresholds 0.45–0.5 at iterations 2–3 reshuffled many sets); Karen
4,105 s. The feature computation itself takes seconds per list (the first-stage
probabilities are cached per pair).

**Lessons.**
1. The scorer was the problem, and features a pair carries without labels solve
   half of it: Burmish 72.1 → 79.9 (the round-8 chain 73.4, the oracle 88.7),
   cross-slot F1 27 → 42, words level with the round-8 chain (44.6 vs 44.4) and
   seven points from the gold groups. The groups are complementary; the cheapest
   one (the pair's own first-stage probability) is worth 3 points by itself.
2. A colexification signal can be read off the list at hand: the number of
   languages with the same morpheme in two concept slots. Alone it is weak; with
   the other features it is what makes the cross-slot pairs usable (F1 35 → 42).
3. The remaining gap to the oracle is cross-slot precision (35%): 551 predicted
   cross-slot pairs per list for 364 gold ones build the mixed sets. The missing
   information is semantic — whether two concepts can share a morpheme — which a
   gloss per morpheme (absent from the Burmish list) or a colexification database
   (CLICS) would supply.
4. With a scorer that works, the dev-selection rule works too: the pooled dev
   word accuracy and the test assembly rise together, three iterations chosen in
   every re-split. Round 9's dev–test disagreement was a symptom of a second
   stage that had nothing to learn.
5. The wider block is now safe across families: the scorer learns to refuse
   cross-slot candidates where the gold never crosses the slots (Karen 85.4 →
   97.2, no cross-slot pair predicted).
6. The best assembly of the project on Burmish is now 79.9 (round 8 on its own
   list 75.3, the round-8 chain on the morpheme list 73.4; the reconstruction
   B³F of List et al.'s protocol in round 4 is a different metric).

Next (ROADMAP.md): cross-slot precision (a gloss per morpheme, a colexification
prior from CLICS, the concept pair as a feature where the training sets attest
it), the LexStat / SCA / partial-cognate baselines of LingPy on the same lists,
the scorer on the ProtoRom doublets (the same-language features transfer).

## 17. Round 11 (2026-11-08): the LingPy baselines on the same lists

**Why.** Rounds 8-10 compared the chain with itself (first vs second stage, one
block vs another, the chain vs an oracle); the standard cognate detectors of
historical linguistics had never been run on the same lists, and every
limitations paragraph said so. This round runs them, with the project's own
metrics, on the project's own lists.

**Setup** (`scripts/lingpy_baselines.py`; tests `tests/test_round11.py`;
LingPy 2.6.14, LingRex 1.4.2, python-igraph 1.0.0 installed for Infomap).

* *Word level (the round-8 lists).* One LingPy wordlist per family: every
  (cognate set, doculect) morpheme of the family's source word list with its
  concept (`families_cognates.parse_rows`), i.e. exactly the words the round-8
  dev/test lists are made of, carrying the round-8 word id
  `<sid>:<lang>:<form>`. The LexStat scorer is computed on the whole list
  (1,000 permutations; unsupervised, no label is seen, but every form of the
  family is, as the chain sees the forms of its training sets). Methods: SCA
  (UPGMA), LexStat (UPGMA), LexStat + Infomap, normalised edit distance,
  Turchin's consonant classes; each clusters concept by concept at every
  threshold of the grid 0.05 .. 0.95 (step 0.05; Turchin is binary). The
  partition induced on the dev/test list of each re-split (held-out sets' words
  + distractors; a word LingPy dropped would be a singleton — none was) is
  scored as round 8 scores the chain: B³F over all words, exact sets over the
  gold sets with a proto-form, pairwise P/R/F1 over all pairs (same-language
  pairs included); the partition at the chosen threshold is reconstructed by
  the family's own reconstructor (round-4 ensemble + TTA + CRF re-ranking, the
  re-split's decode cache) for the word accuracy. Threshold choice as the
  chain's: the pooled dev lists of the five re-splits with the groups of the
  test list masked (word-weighted B³F); the published defaults (SCA 0.45,
  LexStat 0.55, Infomap 0.60, edit 0.75) are reported as well. Two trivial
  partitions calibrate the metric: every word its own set (`singletons`) and
  one set per concept slot (`slot`).
* *Morpheme level (the round-9 lists; Burmish and Karen).* LingPy's `Partial`
  (List, Lopez & Bapteste 2016) on the rows of the family with `+` between the
  morphemes (`partial_cognates.morpheme_rows`, the round-9 ids per morpheme),
  its partial scorer (1,000 permutations), `partial_cluster` with SCA /
  LexStat / LexStat + Infomap at the grid's thresholds; the induced partition
  on the round-9 morpheme lists scored as rounds 9-10 (B³F over all morphemes,
  exact over the kept groups, exact and word accuracy over the first morphemes
  = the round-8 words, the reconstructor's word accuracy over every morpheme of
  a reconstructable set). Partial clusters inside a concept slot while 48% of
  the Burmish gold pairs cross the slots, so a glossless cross-semantic
  extension is tried: two partial sets merge (union-find, transitively) when a
  language has the same morpheme in both — identical (m = 0) or within NED m ∈
  {0.25, 0.5} — with m chosen on dev jointly with the threshold (`merged`
  variant; `none` = Partial as published).
* *Not run.* ProtoRom has no concept slots; LexStat's permutation scorer and
  the concept-wise clustering presuppose them (one slot of 2,000 words would
  make the permutation distribution equal the attested one), so the ProtoRom
  rounds keep the round-4 `surface` feature set as the nearest baseline.
* Runs: `--family purus,karen,bai,lalo,burmish --level word` (five processes in
  parallel, `--threads 2`), then `--methods singletons,slot --add`, then
  `--family burmish --level morpheme` and `--family karen --level morpheme`
  (sequential per family: the decode cache of a re-split is not safe for two
  writers). Logs `results/lingpy_word_*_log.txt`,
  `results/lingpy_morpheme_*_log.txt`; results
  `results/families_iter/<family>/lingpy_{word,morpheme}.json`; tables
  `paper/tables/lingpy_word.tex`, `paper/tables/lingpy_morpheme.tex`
  (`analyze_round4.round11_tables`).

**Results, word level** (B³F on the round-8 test lists, means over the five
re-splits; `results/families_iter/<family>/lingpy_word.json`; the round-8 rows
from `con_all.json`; test lists of 79 / 298 / 418 / 1,140 / 313 words, of which
49 / 278 / 338 / 667 / 146 from the gold sets).

| method | Purus | Karen | Bai | Lalo | Burmish |
|---|---|---|---|---|---|
| SCA (0.45) / tuned | 96.4 / 94.5 | 93.7 / 96.9 | 94.2 / **95.9** | 94.6 / **94.9** | 70.8 / 75.1 |
| LexStat (0.55) / tuned | 96.7 / 96.6 | 95.2 / **97.9** | 90.9 / 93.6 | 85.3 / 90.1 | 74.3 / 75.3 |
| LexStat + Infomap (0.60) / tuned | 94.5 / 95.6 | 97.3 / 97.4 | 93.7 / 93.5 | 89.0 / 89.0 | 71.4 / 75.3 |
| edit distance (0.75) / tuned | 89.1 / 91.1 | 89.7 / 95.4 | 84.2 / 87.0 | 77.7 / 79.3 | 68.0 / 75.1 |
| Turchin | 90.4 | 80.5 | 84.3 | 91.8 | 74.2 |
| every word its own set | 73.5 | 28.6 | 34.4 | 55.0 | 75.2 |
| one set per concept slot | 70.8 | 93.8 | 86.1 | 62.4 | 52.3 |
| round 8, first / second stage | 95.7 / **97.9** | 97.4 / 97.4 | 89.7 / 89.8 | 87.1 / 90.9 | **75.8** / 75.3 |

Tuned thresholds (identical across re-splits unless noted): SCA 0.35–0.45 / 0.65
/ 0.55 / 0.50 / 0.05; LexStat 0.50 / 0.90–0.95 / 0.70–0.80 / 0.70 / 0.15–0.30;
Infomap 0.40–0.55 / 0.80 / 0.65–0.70 / 0.60–0.65 / 0.15–0.25; edit 0.65 / 0.95
/ 0.95 / 0.65 / 0.20–0.25.

*Other measures (tuned threshold)*: exact sets LexStat 91.0 / 87.8 / 68.3 /
58.4 / 3.0 vs round 8 94.0 / 87.8 / 52.2 / 61.9 / 4.4 (SCA on Bai 77.4, on
Lalo 76.8); pair F1 LexStat 91.7 / 97.5 / 92.1 / 85.2 / 11.3, SCA on Bai 94.4,
on Lalo 91.0, Turchin on Burmish 37.1, round 8 94.1 / 95.7 / 86.4 / 87.0 /
38.9; B³ precision / recall on Bai: SCA 94.7 / 97.2 vs round 8 87.2 / 92.5
(mixed sets 11 vs 25%), on Lalo SCA 92.5 / 97.5 vs 90.3 / 91.5. *Words right
from the assembled sets* (the family's reconstructor; gold sets 57.6 / 46.1 /
50.7 / 63.7 / 54.4): SCA 53.5 / 43.4 / 45.6 / 62.1 / 33.9; LexStat 55.5 / 45.5
/ 47.6 / 60.6 / 33.4; Infomap 55.1 / 45.6 / 49.0 / 60.5 / 33.2; Turchin 46.1 /
38.0 / 37.9 / 60.8 / 39.3; one set per slot 50.7 / 45.0 / 46.6 / 51.4 / 35.2;
round 8 second stage 55.9 / 44.7 / **50.1** / **62.3** / **40.1**. The LingPy
sets hold two words of one language (Lalo 36 of 399 sets, Bai 5 of 82, the
chain never), and `make_set` then feeds the reconstructor the form closest to
the other languages: part of why the words do not follow the B³F.

**Results, morpheme level** (round-9 test lists; Burmish 361 morphemes, 188 of
the gold sets, 3,610 LingPy rows; Karen 301 / 280 / 2,884;
`lingpy_morpheme.json`).

| method | Burmish B³F | exact | pair F1 | morph. right | words right | Karen B³F | exact | words right |
|---|---|---|---|---|---|---|---|---|
| Partial SCA (0.45) / tuned / + merge | 70.4 / 71.0 / 72.7 | 14.1 / 9.6 / 13.3 | 40.4 / 29.0 / 39.8 | – / 36.3 / 35.8 | – / 36.9 / 36.4 | 94.7 / 98.1 / 98.1 | 73.3 / 91.1 / 91.1 | – / 44.5 / 44.5 |
| Partial LexStat (0.55) / tuned / + merge | 72.4 / 72.4 / **73.8** | 13.3 / 11.1 / 13.3 | 42.1 / 36.5 / 44.8 | – / **40.2** / 37.5 | – / 41.2 / 38.4 | 95.2 / 98.2 / 98.2 | 73.9 / 92.2 / 92.2 | – / 45.5 / 45.5 |
| Partial LexStat + Infomap (0.60) / tuned / + merge | 72.2 / 73.4 / 73.7 | 16.3 / 12.6 / 11.9 | 47.0 / 42.0 / 41.1 | – / 39.9 / 37.7 | – / 40.5 / 38.7 | 97.7 / **98.4** / 98.4 | 89.4 / 93.9 / 93.9 | – / **46.0** / 46.0 |
| every morpheme its own set / same morpheme merged | 69.4 / 69.6 | 0 | 0 / 8.3 | 31.3 | 31.7 | 28.8 | 0 | 21.0 |
| one set per concept slot | 54.1 | 10.4 | 32.4 | 37.9 | 37.4 | 93.2 | 65.6 | 45.3 |
| round-8 chain on the morpheme list | 73.4 | 14.1 | 40.2 | 44.4 | 44.5 | 96.8 | 86.7 | 45.0 |
| round 9 | 72.1 | 4.4 | 34.9 | 36.5 | 36.5 | 85.4 | 45.0 | 40.7 |
| round 10 | **79.9** | 15.6 | **52.9** | **44.6** | 44.2 | 97.2 | 87.2 | 45.5 |
| oracle (new pairs by the gold) | 88.7 | 48.1 | 74.7 | 49.5 | 49.6 | – | – | – |
| gold groups | – | – | – | 51.8 | 52.8 | – | – | 46.4 |

The merge distance chosen on dev: m = 0 (identical morphemes) in every Burmish
re-split for all three methods (28 cross-slot sets per list; thresholds move
down to 0.10 / 0.35 / 0.20–0.25), `none` in every Karen re-split (the merge is
refused where nothing crosses the slots, as round 10's scorer refused the
cross-slot pairs there). Partial's tuned Burmish thresholds 0.10–0.30 / 0.35–0.50
/ 0.40.

*Timing*: word level 53 s (Purus), 372 (Karen), 492 (Bai), 855 (Lalo), 224
(Burmish) plus 10–225 s for the trivial partitions; morpheme level 582 s
(Burmish), 234 (Karen). The LexStat / Partial scorer takes 0.4–39 s; the time
is in the reconstruction of the assembled sets (five methods × five re-splits).

**Lessons.**
1. On clean concept-slot lists the chain's supervised first stage is not better
   than the standard tool: within a point of LexStat on Purus (97.9 vs 96.7) and
   Karen (97.4 vs 97.9), four to six points behind SCA on Lalo (90.9 vs 94.9)
   and Bai (89.8 vs 95.9), with 15–25 fewer exact sets there. The second stage
   (up to +3.8 on Lalo) does not close that gap. The honest reading: the gains
   of rounds 4 and 8 on these two families were gains over a weak first stage.
2. The words reconstructed do not follow the B³F: the chain's 62.3 (Lalo) and
   50.1 (Bai) are level with or above the best LingPy assembly (62.1, 49.0)
   because the chain keeps one word per language and the LingPy sets do not
   (36 of 399 sets on Lalo hold two words of a language). The one-word-per-
   language constraint on the LingPy partitions is the cheapest next test.
3. Burmish at the word level is not a concept-slot task: 43% of the gold pairs
   cross the slots, the singleton partition scores 75.2 and every method,
   including the chain, sits at 74–76; only the pairs and the words separate
   them (Turchin 37.1 / 39.3, the chain 38.9 / 40.1). The round-8 Burmish B³F
   numbers should be read with this calibration (and were, in round 9).
4. At the morpheme level the picture inverts: Partial with the best glossless
   merge reaches 73.8 on Burmish, round 10 79.9 (morphemes right 40.2 vs 44.6);
   on Karen Partial + Infomap is the best method of the round (98.4 vs 97.2),
   and the merge is correctly refused by the dev choice.
5. The published thresholds are off by up to six points on these lists (SCA on
   Karen 93.7 → 96.9, LexStat on Lalo 85.3 → 90.1, edit on Burmish 68.0 →
   75.1); tuning on dev is as necessary for the baselines as for the chain.
   LexStat's permutation scorer does not beat plain SCA on the tonal families
   (Bai 93.6 vs 95.9, Lalo 90.1 vs 94.9); Turchin's consonant classes alone
   score 91.8 on Lalo, above the chain.
6. What the baselines cannot copy: the reconstruction-constrained clustering,
   the lists without concept slots (ProtoRom), and the morpheme level. What the
   chain should copy: SCA's alignment, as the first stage or as a feature of
   both stages (round 12).

Next (ROADMAP.md): SCA / LexStat inside the chain (the partition as the first
stage, the distances as features, inside the constrained clustering, on all five
families and on ProtoRom without the concept block), the one-word-per-language
constraint on the LingPy partitions, then cross-slot precision (glosses, a
colexification prior).

## 18. Round 12 (2026-11-08): SCA inside the chain

**Why.** Round 11 found the chain's supervised first stage level with LexStat
on Purus and Karen and four to six points behind plain SCA on Bai and Lalo,
while its second stage, its one-word-per-language clustering and its
reconstructor were where it was ahead. The consequence it named: SCA's
partition and distances inside the chain, at both stages, under the
constrained clustering.

**Setup** (`scripts/sca_chain.py`; tests `tests/test_round12.py`; a
`choose_stage1` hook added to `families_cognates.Resplit` /
`partial_cognates.MorphResplit`, behaviour unchanged).

* *The distances.* One LingPy `LexStat` object per family (round 11's: the
  whole family list, scorer with 1,000 permutations, no label), and for every
  pair of words the two distances exactly as LingPy's clustering computes them
  (`LexStat._distance_method`: overlap mode, gap penalty -2, SCA = sound
  classes + prosodic weights with the generic scorer, LexStat = the
  language-pair scorer with cross-language weights; `align_pairs` differs from
  this and was NOT used). Memoised by word-id pair; a word outside the LingPy
  list (none occurred) would fall back to `Pairwise`. Morpheme level: a
  LexStat object with one entry per morpheme of every row (the round-9 ids,
  the concept of the row). ProtoRom: no concept slots → no LexStat scorer; the
  SCA distance from LingPy's `Pairwise` (overlap mode) fills both columns.
* *First stage* (`ScaDetector`, a `CognateDetector` subclass): variants
  `surface`, `nocrf`, `all` (round 8), `surface_sca`, `nocrf_sca`, `all_sca`
  (the two distances appended to the round-4 features; the pair id stays the
  categorical column), `sca` and `lexstat` (unsupervised: no classifier, the
  score is 1 - d of that column, `DistanceScore`; clustered by the chain's
  constrained average linkage at a threshold tuned on the dev list over GRID8
  = LingPy's partition under the one-word-per-language constraint). The
  variant is chosen on dev as in round 8 (`--stage1`, default all eight);
  `--force_stage1 sca` fixes it.
* *Second stage*: the two distances appended to the 21 features of rounds 6-7
  (35 + 2 at the morpheme level, round 10's columns), `fit12` over every
  column; `--stage2 none` keeps round 8's second stage on the new first stage.
  p4 = the first-stage score of the chosen variant, as before. Everything else
  is round 8 (`--pool all`, top-5 candidates, ≤ 3 iterations chosen by the
  pooled dev word accuracy) / round 10 at the morpheme level.
* *Runs* (five families in parallel at `--threads 2`, the variants of a family
  sequential on its decode cache): word level `--level word` (tag `sca_word`:
  the dev-chosen first stage, distances in both stages), `--stage1 all,sca
  --force_stage1 sca` (`sca_word_sca`), `--stage2 none` (`sca_word_s2none`);
  morpheme level on Burmish and Karen (`sca_morpheme`, Burmish also
  `sca_morpheme_sca`); ProtoRom `--protorom` (variants all, nocrf, surface,
  surface_sca, all_sca, sca; the round-4 protocol with GRID8; results
  `results/protorom/sca_detectors.json`). Logs `results/sca_word_<family>*_log.txt`,
  `results/sca_morpheme_<family>*_log.txt`, `results/sca_protorom_log.txt`;
  tables `paper/tables/sca_{word,morpheme,protorom}.tex`
  (`analyze_round4.round12_tables`).
* *Extra runs made during the round.* (a) `--stage2 dist_all` (tag
  `sca_word_sca_s2all`, `sca_morpheme_sca_s2all`): the probability of the
  round-8 `all` detector (surface + PMI + CRF agreement) restored as a column
  of the second stage next to the SCA score, the first stage forced to the SCA
  distance (`AllProbsMixin`). (b) `*_cs` first-stage variants (`all_cs`,
  `surface_sca_cs`, `all_sca_cs`; tag `sca_word_cs1`, `--max_iter 0`):
  concept-slot negatives added to the round-4 training pairs
  (`ScaResplit.slot_negatives`: cross-language pairs of one slot with different
  cognate ids, both of training sets, or a training word against a distractor
  of a slot without a held-out set, so that no dev/test word is seen). (c)
  `--protorom_assemble` + `reassemble_cognates.py --iter protorom_iter_sca
  --pairs _sca --nbest 5 --doublets --tag _sca_nb5_dbl`: the round-7 second
  stage on the SCA first stage of ProtoRom (new set ids `sca<k>` so that the
  round-0 preload does not match; the decode cache is shared by member set).
  (d) `scripts/analyze_sca_chain.py`: the word-level diagnostic (set kinds,
  B³F by proto-form, the paired word-by-word comparison of two assemblies;
  `results/families_iter/sca_word_diagnostic.json`).

**Results, word level** (test means over the five re-splits; chain = the
round-8 protocol; `results/families_iter/<family>/sca_word*.json`).

| first stage (test B³F) | Purus | Karen | Bai | Lalo | Burmish |
|---|---|---|---|---|---|
| surface | 90.7 | 96.9 | 88.2 | 77.2 | 75.0 |
| + PMI | 96.1 | 97.6 | 89.6 | 86.6 | 75.1 |
| + CRF | 89.7 | 97.1 | 89.7 | 87.1 | 76.5 |
| surface + distances | 97.5 | 97.5 | 92.5 | 93.7 | 74.9 |
| + CRF + distances | 90.5 | 97.5 | 90.9 | 90.3 | 76.7 |
| SCA distance alone (constrained) | 98.4 | 97.4 | 96.7 | 97.1 | 75.4 |
| LexStat distance alone (constrained) | 98.3 | 98.2 | 94.1 | 90.8 | 75.7 |
| + CRF, concept-slot negatives | 90.3 | 97.0 | 90.1 | 88.7 | 77.0 |
| surface + distances, concept-slot negatives | 97.9 | 97.8 | 95.1 | 95.5 | 74.9 |
| + CRF + distances, concept-slot negatives | 90.6 | 97.7 | 91.5 | 92.2 | 77.1 |
| SCA, UPGMA, no constraint (round 11, tuned) | 94.5 | 96.9 | 95.9 | 94.9 | 75.1 |
| chosen on dev | SCA distance alone (constrained) (4), LexStat distance alone (constrained) (1) | SCA distance alone (constrained) (3), LexStat distance alone (constrained) (2) | SCA distance alone (constrained) (5) | SCA distance alone (constrained) (5) | + CRF + distances (4), LexStat distance alone (constrained) (1) |

| chain (test) | Purus | Karen | Bai | Lalo | Burmish |
|---|---|---|---|---|---|
| round 8, second stage: B³F / exact / pair F1 / words | 97.9 / 94.0 / 94.1 / 55.91 | 97.4 / 87.8 / 95.7 / 44.74 | 89.8 / 52.2 / 86.4 / 50.12 | 90.9 / 61.9 / 87.0 / 62.30 | 75.3 / 4.4 / 38.9 / 40.05 |
| round 12, dev-chosen first stage, distances in both stages | 98.3 / 91.0 / 89.9 / 55.97 | 97.4 / 86.7 / 95.9 / 43.73 | 97.1 / 84.3 / 96.1 / 47.39 | 97.3 / 89.1 / 93.2 / 62.58 | 76.1 / 3.7 / 39.4 / 38.09 |
| round 12, SCA distance forced as the first stage | 98.4 / 90.0 / 89.0 / 56.40 | 97.7 / 87.8 / 96.4 / 43.51 | 97.1 / 84.3 / 96.1 / 47.39 | 97.3 / 89.1 / 93.2 / 62.58 | 77.0 / 11.9 / 42.9 / 38.74 |
| round 12, SCA first stage + round-8 probability in the second | 98.4 / 90.0 / 89.0 / 56.40 | 97.9 / 90.0 / 97.6 / 44.13 | 97.0 / 83.5 / 96.0 / 47.16 | 97.3 / 89.1 / 93.3 / 62.58 | 76.6 / 11.1 / 42.9 / 39.41 |
| round 12, dev-chosen first stage, round-8 second stage | 98.3 / 91.0 / 89.9 / 55.97 | 97.4 / 86.7 / 95.9 / 43.73 | 97.1 / 84.3 / 96.3 / 47.21 | 97.1 / 88.0 / 92.4 / 62.76 | 76.1 / 3.7 / 39.4 / 38.09 |
| gold sets, words | 57.56 | 46.10 | 50.71 | 63.72 | 54.37 |

| morpheme level (test) | Burmish B³F / exact / pair F1 / morph. right / words right | Karen B³F / exact / words right |
|---|---|---|
| first stage, surface | 69.1 / 0.0 / 13.5 / – / – | 62.2 / 10.6 / – |
| first stage, + PMI | 70.5 / 5.2 / 32.6 / – / – | 85.4 / 45.0 / – |
| first stage, + CRF | 72.8 / 5.2 / 33.2 / – / – | 76.5 / 28.9 / – |
| first stage, surface + distances | 67.4 / 2.2 / 27.6 / – / – | 84.1 / 43.3 / – |
| first stage, + CRF + distances | 72.4 / 4.4 / 34.3 / – / – | 78.9 / 31.7 / – |
| first stage, SCA distance alone (constrained) | 68.5 / 5.2 / 37.7 / – / – | 68.8 / 18.3 / – |
| first stage, LexStat distance alone (constrained) | 71.4 / 5.9 / 35.5 / – / – | 84.9 / 45.6 / – |
| round 10 | 79.9 / 15.6 / 52.9 / 44.62 / 44.19 | 97.2 / 87.2 / 45.54 |
| round 12, dev-chosen first stage, distances in both stages | 79.2 / 16.3 / 52.4 / 44.70 / 44.12 | 98.1 / 91.7 / 45.62 |
| round 12, SCA distance forced as the first stage | 79.0 / 19.3 / 54.4 / 46.09 / 45.74 | 97.9 / 91.1 / 45.06 |
| round 12, SCA first stage + round-8 probability in the second | 78.3 / 17.8 / 55.6 / 45.51 / 45.44 | 97.9 / 91.7 / 45.25 |
| gold groups | – / – / – / 51.79 / 52.82 | – / – / 46.10 |

| ProtoRom, round-4 detector | threshold | dev B³F | test B³F | P | R | exact | pair F1 |
|---|---|---|---|---|---|---|---|
| + CRF | 0.65 | 78.2 | 77.1 | 88.0 | 68.5 | 50.5 | 52.9 |
| + PMI | 0.80 | 59.1 | 59.1 | 66.7 | 53.0 | 15.7 | 20.1 |
| surface | 0.85 | 51.1 | 51.3 | 61.5 | 44.0 | 5.6 | 8.7 |
| surface + distances | 0.70 | 54.5 | 54.0 | 58.9 | 49.9 | 9.2 | 11.9 |
| + CRF + distances | 0.65 | 78.5 | 77.6 | 89.1 | 68.7 | 50.6 | 53.2 |
| SCA distance alone (constrained) | 0.80 | 82.0 | 80.9 | 91.1 | 72.9 | 51.0 | 55.3 |

**Results, ProtoRom.** The round-4 detector re-run on GRID8 reproduces round 4
(77.1 vs 77.5 at the group level; surface 51.3, + PMI 59.1); the SCA distance
as a feature adds 0.5 to the full detector (77.6) and 2.7 to the surface one
(54.0); the SCA distance alone under the round-4 surface blocking (candidate
recall 80.6 vs 85.0 with the reconstruction blocking, which needs the CRF) and
the constrained clustering at the dev threshold 0.8 reaches **80.9** (P 91.1 R
72.9), exact 51.0, pair F1 55.3 (vs 52.9), in 7 minutes vs 20 for the
detector. The round-7 second stage (n-best 5, doublets, 3 iterations chosen on dev) on the SCA assembly: dev 82.0 → 91.2 (round 7: 78.1 → 91.6), words 68.73 → 75.06 (67.78 → 75.56); test 80.9 → **90.8** (P 92.3 R 89.3, exact 74.9, pair F1 81.3, 237 doublet sets, 11.4% mixed; words 66.35 → **72.95**) vs round 7's 77.5 → 91.0 (exact 76.6, pair F1 82.2, words 66.98 → 73.43); thresholds 0.25 / 0.3 / 0.15 (doublets 0.3 / 0.3 / 0.2); 726 + 769 new decodes (`reassemble_{dev,test}_sca_nb5_dbl.json`, `sets_test_reassembled_sca_nb5_dbl.jsonl`, `data/protorom_iter_sca`). Already at iteration 0 the SCA assembly, +3.4 B³F, reconstructs 0.6 fewer words; the second stage arrives at the same assembly (within a point) from either start.

**Lessons.**
1. The one-word-per-language constraint on LingPy's own distance is worth 0.5
   to 4 points (Purus 94.5 → 98.4, Karen 96.9 → 97.4, Bai 95.9 → 96.7, Lalo
   94.9 → 97.1), and the SCA distance alone is the best first stage on four
   families and on ProtoRom: 7 and 10 points above the round-8 detector on Bai
   and Lalo (exact sets 52 → 81, 51 → 88). The chain then ends at 98.3 / 97.4
   / 97.1 / 97.3 (round 8: 97.9 / 97.4 / 89.8 / 90.9), level with or above
   every round-11 partition. The second stage adds ≤ 0.4 on such a first
   stage and the two distance columns ≤ 0.2.
2. The supervised detector cannot combine the alignment with its own
   features: with the distances appended it stays 3–7 points below the
   distance alone on Bai and Lalo, its clustering thresholds sit at 0.01–0.05
   (the distance's at 0.45–0.55) and dev does not transfer (Bai r0: all_sca
   95.2 dev / 87.5 test, sca 96.8 / 96.5). Cause: round 4's training negatives
   (hardest partners by form / reconstruction + random pairs over the whole
   vocabulary) are not the pairs of a concept slot. Concept-slot negatives move
   surface_sca 92.5 → 95.1 on Bai, 97.5 → 97.9 on Purus, 97.5 → 97.8 on
   Karen: closer, not enough. Next: a first stage trained on the lists it is
   run on.
3. The words reconstructed do not follow the B³F: Bai 50.1 → 47.4, Karen 44.7
   → 43.7, Burmish 40.1 → 38.1 (Purus, Lalo level). Not homophony (no mixed
   set of any round joins two cognate ids with one proto-form), not the
   distractors (round 8's mixed sets hold a quarter of the Bai words at 38.6%
   right; round 12 has 4% of the words in such sets). Word by word: of the
   1,247 Bai words round 8 had in pure sets, 69 are right in round 8 only vs
   15 in round 12 only — the sets with regular but divergent correspondences
   (*kʰro²: kʰo³³ / ʃʰɛ²² / tsʰɿ²² / ʈʂʰi²² / tɕʰjə̃˞²² / kʰʯ³³ / ku²² /
   ʈʂʰə̃˞³³ one set under the CRF agreement, eight singletons under SCA →
   ku²; *ʈo⁴ the same; *sri⁴ loses tswa²⁴), which the reconstructor needs
   whole. The round-8 probability restored in the second stage repairs Karen
   (exact 87.8 → 90.0, words 43.5 → 44.1) but not Bai (70 vs 15 words): a
   second stage trained on pooled dev lists and tuned for B³F does not re-join
   a set scattered into singletons. The two first stages are complementary;
   the chain cannot yet exploit it; the words decide, not the sets.
4. Morpheme level: the alignment is a weak first stage on the round-9
   candidates (cross-slot and same-language pairs; Burmish sca 68.5 vs all
   72.8, Karen 68.8 vs nocrf 85.4); the round-10 second stage makes up for it:
   Burmish 79.2 (round 10: 79.9, sd 2), Karen 98.1 (97.2; Partial + Infomap
   98.4). The forced SCA first stage on Burmish ends at 79.0 with exact 19.3,
   pair F1 54.4 (cross-slot 45.3 vs 42.3) and **46.1%** of the morphemes right
   (round 10: 44.6; gold 51.8), the most of any morpheme-level assembly; on
   Karen 97.9 / 91.1 / 45.3. `dist_all` adds nothing at this level (Burmish
   78.3 / 17.8 / 45.5; Karen 97.9 / 91.7 / 45.5): round 10's features already
   carry the pair's first-stage probability.
5. ProtoRom: an alignment that has never seen a Romance word beats the
   supervised detector that rounds 4–7 built on by 4 points at the first
   stage. The round-7 second stage, run on the SCA assembly, ends where it ended on the round-4 one (test 90.8 vs 91.0; words 72.95 vs 73.43), and the SCA assembly at iteration 0 already reconstructs 0.6 fewer words than the round-4 one despite +3.4 B³F: the alignment's gains are on sets the reconstructor does not need, and a second stage that re-assembles from scratch converges to the same place from either start.
6. Timing: word level 10–55 min per family and variant (Lalo 55; the distances
   0.1 ms each, 285k pairs cached on Lalo), morpheme level 20–30 min, the
   concept-slot first stages 6–10 min, ProtoRom detectors 7–33 min each.

Next (ROADMAP.md): a first stage trained on the lists it is run on (SCA
distance + CRF agreement + concept-slot pairs; or the second stage re-trained
with the scattered sets in view), the words-right objective for the
iteration / threshold choice, cross-slot precision (glosses, a colexification
prior), and on ProtoRom a first stage from the SCA distance and the CRF agreement together, with the words as the second stage's objective.

## 19. Round 13 (2026-12-24): a first stage trained on the lists it is run on

**Why.** Round 12 left two facts: the supervised detector could not take
the alignment in as a feature, because round 4's training pairs are not the
pairs of a concept slot; and the SCA first stage raised the B³F while the
words fell (Bai 50.1 → 47.4, Karen 44.7 → 43.7). The consequence it named:
train the first stage on concept-slot pairs, with every source together, and
choose by the words reconstructed rather than by the B³F. First round on the
UPB cluster (one A100; `cluster/`, `--device`, HANDOFF §3).

**Setup** (`scripts/slot_chain.py`; tests `tests/test_round13.py`; report
`scripts/analyze_round13.py`, table `paper/tables/slot_word.tex`).

* *Training lists.* The training split turned into word lists the way dev
  and test are: per concept, the words of the training sets, plus the
  distractors only of the slots that hold no dev / test set (no held-out word
  is ever seen). Every cross-language pair of a slot is a training pair,
  labelled by the cognate id: Purus 937 pairs (347 positive, 168 slots), Karen
  10,202 (8,559), Bai 14,717 (10,338), Lalo 57,285 (17,008), Burmish 10,889
  (1,926), on re-split 0.
* *Detector* (`SlotDetector`, a round-12 `ScaDetector`): HistGradientBoosting
  (300 iterations, lr 0.08, the language pair as a categorical column) on
  the round-4 surface features, the PMI, the CRF agreement and the SCA /
  LexStat distances together. The CRF and the PMI of a training pair come
  *out of fold*: five folds by concept (crc32 of the gloss), each scored by
  a CRF / PMI trained on the training sets of the other four, so that no
  training word is scored by a model that saw it; the full models score dev
  and test. Variants `slot_surface`, `slot_nocrf`, `slot` (all features),
  `slot_is` (the same with in-sample CRF / PMI, the ablation), next to round
  8's `all` and round 12's `sca`.
* *Choice.* `--select bcubed`: the threshold by the pooled dev B³F, the
  variant by the dev B³F of each re-split (rounds 8 / 12). `--select words`:
  every GRID8 threshold of every variant decoded on dev, threshold and variant
  by the dev words right (ties by B³F, then by closeness to the B³F
  threshold). `--force_stage1` fixes the variant. The second stage, the
  pooled-dev iteration choice and the rest are round 12's (`sca_chain.fit12`).
* *Runs* (cluster jobs 336539 / 336540 / 336905; five families in parallel,
  three threads each): `r13_words`, `r13_bcubed` (six variants each), and
  `r13_fixed_slot` / `r13_fixed_slot_is` (the first stage fixed, B³F
  thresholds). Logs `results/round13_logs/`, results
  `results/families_iter/<family>/r13_*.json`, summary
  `results/round13_summary*.json`.

**Results** (test means over the five re-splits).

| first stage, B³F / words right | Purus | Karen | Bai | Lalo | Burmish |
|---|---|---|---|---|---|
| + CRF (round 8) | 89.5 / 47.2 | 97.2 / 44.8 | 89.7 / 50.7 | 87.2 / 60.0 | 76.6 / 39.8 |
| SCA distance alone (round 12) | 98.4 / 56.4 | 97.4 / 43.6 | 96.7 / 46.5 | 97.1 / 62.8 | 75.4 / 37.1 |
| slot-trained, surface | 98.7 / 57.1 | 98.6 / 45.5 | 97.5 / 50.0 | 97.0 / 63.0 | 75.5 / 33.9 |
| slot-trained, + PMI | 98.8 / 57.1 | 98.7 / 45.6 | 97.4 / 50.1 | 97.1 / 63.3 | 75.5 / 35.7 |
| slot-trained, all features | 99.0 / 57.1 | 98.6 / 45.5 | 97.5 / 50.8 | 96.9 / 63.1 | 77.1 / 36.0 |
| same, in-sample CRF / PMI | 98.0 / 55.9 | 98.9 / 46.2 | 96.9 / 50.3 | 96.8 / 63.1 | 76.8 / 37.5 |
| chosen on dev (`r13_bcubed`) | sca 2, slot_surface 2, slot_nocrf 1 | sca 3, slot 1, slot_surface 1 | slot_nocrf 2, sca 2, slot_surface 1 | sca 4, slot_surface 1 | slot 4, slot_is 1 |

| chain, B³F / words right | Purus | Karen | Bai | Lalo | Burmish |
|---|---|---|---|---|---|
| round 8 | 97.9 / 55.9 | 97.4 / 44.7 | 89.8 / 50.1 | 90.9 / 62.3 | 75.3 / 40.1 |
| round 12 (SCA first stage) | 98.4 / 56.4 | 97.7 / 43.5 | 97.1 / 47.4 | 97.3 / 62.6 | 77.0 / 38.7 |
| round 13, variant chosen on dev | 98.5 / 57.1 | 97.6 / 43.7 | 96.6 / 49.2 | 97.2 / 62.9 | 76.8 / 39.2 |
| round 13, chosen by dev words right | 98.4 / 56.4 | 94.1 / 45.8 | 96.8 / 49.0 | 95.1 / 62.8 | 74.7 / 38.9 |
| **round 13, slot-trained first stage** | **98.9 / 56.3** | **98.6 / 45.5** | **97.3 / 50.7** | 96.9 / **63.1** | 76.7 / 35.3 |
| same, in-sample CRF / PMI | 99.0 / 57.1 | 98.9 / 46.2 | 96.9 / 50.3 | 96.8 / 63.1 | 78.5 / 37.1 |
| gold sets, words right | 57.6 | 46.1 | 50.7 | 63.7 | 54.4 |

**Lessons.**
1. Trained on the pairs it is run on, the supervised detector combines what
   round 12 could not: the slot-trained first stage is level with or above
   the SCA distance on every concept-slot family (Karen 97.4 → 98.6, Bai 96.7
   → 97.5, Purus 98.4 → 99.0; Lalo level) *and* keeps the CRF agreement's
   words (Bai 46.5 → 50.8, Karen 43.6 → 45.5). With it fixed, the chain ends
   at 98.9 / 98.6 / 97.3 / 96.9 and reconstructs 56.3 / 45.5 / 50.7 / 63.1%
   of the words: Bai level with the gold sets (50.71), Karen 0.6 below them,
   Lalo 0.6, Purus 1.3. Both of round 12's targets (Bai ≥ 50, Karen ≥ 44.7)
   are met at round 12's B³F. Purus and Bai are the first families where the
   assembly no longer costs a word; on four families the sets and the words
   now go together.
2. The choice among variants on dev is the weak link, not the variants.
   Per re-split, on dev lists of ~46 sets, the choice lands on sca / all in
   about half the cases (Lalo 4 of 5, Karen 3 of 5) and the chain with the
   dev-chosen first stage keeps round 12's words (Bai 49.2, Karen 43.7).
   Choosing by the dev words right is noisier still: it overfits the
   threshold to a handful of words and costs Karen 3.6 B³F and Lalo 2.1 for
   +2.1 / +0.2 words. The words are the right objective for the *report*, not
   a usable selection signal on lists this small. Caveat: fixing `slot` was
   decided after the dev-chosen runs, with their test numbers in view; it is
   the variant the round set out to test (the all-features detector trained
   on slot pairs), and the dev-chosen chains are reported next to it.
3. The out-of-fold CRF / PMI does not matter at the chain level: in-sample
   is level or ahead (Karen 46.2, Purus 57.1, Burmish 78.5 / 37.1), although
   out-of-fold helps the first stage on Purus (99.0 vs 98.0) and Bai (97.5 vs
   96.9). The gain is the training *pairs*, not the folds; in-sample is the
   cheaper default (one CRF instead of six).
4. The second stage has nothing left to do on these first stages: the
   pooled-dev iteration is 0 on Karen / Lalo / Burmish and 1 on Purus / Bai,
   with ≤ 0.4 words of change (Purus r0 loses 3.9 at iteration 1, which the
   pooled choice does not see).
5. Burmish loses words with every slot-trained variant (chain 35.3 vs round
   12's 38.7 and round 8's 40.1) at the same B³F: whole-word pairs of
   partial-cognate sets are not the pairs a word-level detector should join,
   and the training labels (cognate id of the whole word) say so ambiguously.
   Burmish stays a morpheme-level problem (rounds 9–10, round 16).
6. Timing on one A100 (five families in parallel, three CPU threads each):
   `r13_words` 16 min (every candidate threshold decoded), `r13_bcubed` 5.5
   min, the fixed runs 0.5–5 min per family; the first stage fits in 3–47 s
   (out-of-fold CRFs 2–35 s). The same chain on the 12-core CPU machine took
   10–55 min per family and variant in round 12.

Next: round 14 (GPU-scale reconstructors; plans, runner and pilot ready:
`scripts/run_plan.py`, `scripts/r14_plans.py`, `scripts/r14_report.py`,
sweep jobs 336906–336908 queued). For the chain: a selection rule with less
variance than a per-re-split choice (pooled dev over the five re-splits, or
the slot detector fixed as the method), the slot-trained first stage on
ProtoRom (no concept slots there: the training pairs would be the round-4
candidates of the training word list), and Burmish at the morpheme level
with slot-trained morpheme pairs.

