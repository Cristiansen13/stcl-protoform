# Where this project can go next

Ordered by expected value per unit of work; each item names what exists in
this repository that it builds on.

Done since this list was written (round 3, 2026-11-04; see EXPERIMENT_LOG.md
section 9): seed ensembles at decoding time (`scripts/ensemble_decode.py`,
`protorec.nn.EnsembleModel`), the Latin-lexicon constraint as a soft
re-ranking feature (`scripts/latin_lexicon.py`, `rerank_crf.py --lexicon`),
the pointer-generator copy mechanism (`protorec.train --copy`), continued
training of the best GRU, and the web demo (`protorec.web`, FastAPI).

Done in round 4 (2026-11-04, EXPERIMENT_LOG.md section 10), which widened the
project beyond the reconstruction pipeline: mined sound-law rule books with a
regularity score and the error linkage (`protorec.soundlaws`,
`scripts/soundlaws.py`); cognate detection and cognate-set assembly with an
end-to-end evaluation from raw word lists (`protorec.cognates`,
`scripts/run_cognates.py`); the second direction (etymon → reflexes) in the
CLI and the demo with a round-trip check; the feedback file of the demo (item
6 below); the pipeline on five further families from List et al. (2022)
(`scripts/run_families.py`); console scripts in `pyproject.toml`.

## 0. What round 4 opened
* **Iterate cognate detection and reconstruction** — done in round 5
  (`scripts/iterate_cognates.py`, EXPERIMENT_LOG section 11): split what the
  CRFs cannot derive, merge what agrees, re-decode what changed; test B³F 77.5
  → 85.3, word accuracy 67.0 → 70.5 (gold sets 80.3), converged in two
  iterations; 87% of the split-off words and 84% of the merges were right,
  and the reflex-prediction model as the split signal gives the same assembly
  (92% of the words in the identical set), so the loop is not tied to the
  CRF. What remains was
  recall; round 6 (`scripts/reassemble_cognates.py`, EXPERIMENT_LOG section 12)
  moved the set-level reconstruction into the detector itself: a second-stage
  detector over the round-4 probability and the derivability / agreement /
  confidence of the current set reconstructions, re-clustering from scratch;
  test B³F 87.8, pairwise F1 52.9 → 77.6, word accuracy 72.9 (gap to gold sets
  7.4 points). Round 7 (`--nbest`, `--doublets`, `scripts/analyze_doublets.py`,
  EXPERIMENT_LOG section 13) read the 15% of gold pairs outside the candidate
  set: two thirds are doublets (two forms of one language for one etymon, which
  one word per language can never hold; ceiling B³F 92.7), one third blocking.
  Candidates from the n-best lists are worth three tenths; same-language pairs
  scored by the same second stage and admitted through a tuned doublet
  threshold take the test assembly to B³F 91.0 and 77% exact groups (pairwise
  F1 82.2), the word accuracy to 73.4 only, because a doublet is right as often
  as the set it joins. Next: a doublet model of its own (class weights; the
  rule book's regularity score and a Latin-likeness score to tell learned from
  inherited forms: 26% of the admissions are wrong), the reconstruction of the
  partial sets (the single-reflex problem: 42% accuracy), and re-training the first-stage detector with
  the set-level features on the training word list (needs its assembly and
  reconstruction: hours of decoding). Round 8 (`scripts/families_cognates.py`, EXPERIMENT_LOG
  section 14) ran the second stage on the five List et al. families, end to
  end over the five re-splits, with the distractors of every concept slot in
  the word lists: under the concept block the first stage alone reaches B³F
  87–97 on four families and the second stage adds up to 4 points (Lalo 87.1
  → 90.9, Purus 95.7 → 97.9), the words from the raw lists within 0.6–1.7
  points of the gold sets; without the block the set-level features are worth
  5–14 points but stay 6–27 below the block; pooled training over the
  re-splits beats the own 20–125-set dev list. Next there: a LexStat / SCA baseline from
  LingPy on the same distractor lists, full word lists with every concept of
  the source, and the CRF-agreement feature re-weighted per family (it is
  dropped by the dev choice on Purus and Karen). Round 9 (`scripts/partial_cognates.py`, EXPERIMENT_LOG
  section 15) made the morpheme the unit on Burmish and let the block follow
  the morphemes (links between the occurrences of one morpheme, propagation,
  cross-slot blocking): the candidate recall went from 46 to 95% and an oracle
  over the new pairs assembles at B³F 88.7 (49.5% of the morphemes, gold groups
  51.8), but neither stage scores the cross-slot pairs (72.1; the round-8 chain
  on the morpheme list stays best at 73.4 and 44.4%), dev and test disagree on
  the iterations, and on Karen the wider block costs 11 points. Round 10 (`scripts/cross_slot_scorer.py`, EXPERIMENT_LOG section 16) built
  the scorer from 14 label-free pair features (own first-stage probability,
  propagation, colexification support read off the list, word structure):
  Burmish 72.1 → 79.9 (round-8 chain 73.4, oracle 88.7), cross-slot F1 27 → 42,
  words 44.6 (gold 51.8), dev and test agreeing again; Karen repaired 85.4 →
  97.2. Next: cross-slot precision (a gloss per morpheme, a colexification
  prior from CLICS, the concept pair as a feature where the training sets
  attest it), the LexStat / SCA / partial-cognate baselines of LingPy on the
  same lists, and the scorer's same-language features on the ProtoRom doublets. Round 11 (`scripts/lingpy_baselines.py`, EXPERIMENT_LOG section 17) ran the
  LingPy detectors (SCA, LexStat with UPGMA and Infomap, edit distance,
  Turchin; Partial at the morpheme level, with a glossless cross-semantic
  merge) on the same lists with the same metrics, at the published and at
  dev-tuned thresholds: within a point of LexStat on Purus and Karen, SCA four
  to six points ahead on Bai (95.9 vs 89.8) and Lalo (94.9 vs 90.9) with the
  words reconstructed level or in the chain's favour (one word per language),
  everything at the singleton partition on Burmish at the word level; at the
  morpheme level round 10 six points above Partial on Burmish (79.9 vs 73.8),
  Partial + Infomap a point ahead on Karen (98.4 vs 97.2). Next: SCA / LexStat
  inside the chain (the partition as the first stage, the distances as
  features of both stages, inside the constrained clustering; on ProtoRom
  without the concept block), the one-word-per-language constraint on the
  LingPy partitions, then cross-slot precision (a gloss per morpheme, a
  colexification prior from CLICS). Round 12 (`scripts/sca_chain.py`, EXPERIMENT_LOG section 18) put SCA inside
  the chain: the SCA and LexStat distances as features of both stages and the
  SCA distance alone as the first stage under the one-word-per-language
  clustering, which is the best first stage on Purus, Karen, Bai, Lalo (Bai
  89.7 → 96.7, Lalo 87.1 → 97.1; one to four points above LingPy's own
  partition) and ProtoRom (77.1 → 80.9); the chain ends at 97–98 on the four
  concept-slot families, but the supervised detector cannot take the alignment
  in as a feature (its training pairs are not the pairs of a concept slot;
  concept-slot negatives help without closing the gap) and the words
  reconstructed do not follow the sets (SCA splits the sets with regular but
  divergent correspondences that the CRF agreement joins and the reconstructor
  needs whole: Bai 50.1 → 47.4% of the words). On ProtoRom the round-7 second stage run on the SCA assembly ends where it ended (90.8 vs 91.0; words 73.0 vs 73.4%). Next:
  a first stage trained on the lists it is run on (the SCA distance, the CRF
  agreement and the concept-slot pairs together, or the second stage trained
  with scattered sets in view), the words right as the objective of the
  threshold and iteration choices, then cross-slot precision (a gloss per
  morpheme, a colexification prior from CLICS).
  Round 13 (`scripts/slot_chain.py`, EXPERIMENT_LOG section 19) trained the
  first stage on the concept-slot pairs of the training lists with every
  feature: SCA's B³F and the CRF agreement's words together, and the chain
  reconstructs as many Bai words from the raw lists as from the gold sets
  (50.7%), within 0.6–1.3 on Purus / Karen / Lalo. Open: a selection rule with
  less variance than a per-re-split choice on ~46-set dev lists (the words
  objective overfits them), the slot-trained first stage on ProtoRom (no
  concept slots: train on the round-4 candidates of the training word list),
  slot-trained morpheme pairs for Burmish.
* **Cognate detection with the neural reconstructors**: the CRF-agreement
  feature is the strongest one; the GRU ensemble's reconstruction of a single
  word (the single-reflex rows are in its training data) should be stronger
  still, and a Siamese character model trained on the same pairs is untried.
* **Doublets**: 18% of the ProtoRom etymon groups contain two words of one
  language (PT *ala* / *asa*, ES *batear* / *bautizar*: inherited vs. learned);
  round 7 admits a second word through a gate scored by the second-stage
  detector (74% of the admissions right); a proper treatment still needs a
  borrowing / learned-word detector (the rule book's regularity score of a
  reflex is a first feature for it), and the form fed to the reconstructor is
  chosen by a surface heuristic (an oracle over the forms is worth 3 points on
  the doublet sets).
* **Rule books as constraints**: the regularity score could join the
  re-ranker next to the CRF term, or prune the beam; and the rules could be
  compared with the textbook sound laws of each language (a validation
  resource).
* **Small families**: the unchanged pipeline matches the published SVM on
  Bai, Burmish and Lalo and is behind on Karen (0.83 vs 0.87) and Purus (0.79,
  CRF alone 0.81, vs 0.90). Early stopping fired in 42 of the 50 neural runs
  on dev sets of 20–125 sets, so the stopping point is itself noise: a larger
  patience or cross-validation over the re-splits, continued training
  (`--init`), more seeds, and cross-family pre-training (one model over all
  six families with a family tag) are the obvious next steps; Purus (159
  training sets, where the Transformer collapses) and Karen (10 languages,
  the longest inputs) are where the sequence models need help most.
* **Active learning**: `data/feedback/<family>.jsonl` is written by the demo;
  the retraining loop (`--extra_train` on the accepted corrections) is not
  wired yet.

## 1. Close the gap to the published Transformer numbers (compute)
* **GPU training of the same code** (`protorec.train` is device-agnostic apart
  from `.to(device)`): 200 epochs with batch 1–8 as in Kim et al. (2023) and
  Dinu et al. (2024) would let the Transformer reach its asymptote; our
  learning curves show it still rising at the end of every budget.
* **Seed ensembles** (`results/protorom/ensemble.json` once several seeds
  exist): majority vote / log-prob averaging of 3–5 GRUs is a cheap +1–3 points.

## 2. Use the comparative method's second direction (reflex prediction)
* **Reflex-prediction re-ranker** (Lu et al., LREC-COLING 2024): train
  proto→daughter GRUs (one model, target language tag) and rescore the
  $n$-best list by how many reflexes it regenerates; `scripts/rerank_crf.py`
  already implements the scoring loop with CRFs in place of the reflex model,
  so only the P2D trainer is missing (`protorec.train` with swapped source /
  target is enough).
* **DPD semi-supervision** (Lu et al., ACL 2024): ProtoRom's parent database
  RoBoCoP contains ~20k cognate sets *without* a Latin etymon; the DPD
  architecture learns from them. Our `--extra_train` hook and the P2D model are
  the two building blocks.

## 3. Data
* **Phonetic ProtoRom**: run a grapheme-to-phoneme step (eSpeak-ng, or
  Epitran for it/es/pt/ro/fr + a rule-based Latin G2P) so that FER and
  PanPhon embeddings become meaningful for Romance; `data.load_protorom` only
  needs a `tokenize_ipa` branch.
* **Multi-family training**: the SIGTYP 2022 reflex-prediction data (already
  cloned in `external/ST2022`, 10 families) can be converted by
  `data.load_cmu`-style loaders; a language-family embedding would let one model
  serve all families (transfer learning across families is untested).
* **Gold-standard revision**: the lenient metric (`analyze.lenient`) is a
  rule-based proxy for the linguists' judgement in Dinu et al.; a 300-item
  sample validated by a Romance linguist would turn it into a publishable
  evaluation resource, together with the LLM annotations in
  `results/protorom/llm/categorise_*.jsonl`.

## 4. Models
* **Copy / pointer mechanism**: *done* (round 3, `--copy`); see the log for
  what it gave.
* **Cognate Transformer** (Akavarapu & Bhattacharya, 2023): feed the
  centre-star multiple alignment (`align.center_star_msa`) as a 2-D input
  instead of a concatenation.
* **Constrained decoding**: *done as re-ranking* (round 3): Whitaker's word
  list expanded to citation forms covers 84–86% of the etymons and the
  `mu * [candidate in lexicon]` term is the largest single gain of the project.
  Still open: use the lexicon *inside* beam search (prefix trie), and a
  Medieval/Late Latin source (Du Cange) for the 15% of etymons it misses.

## 5. LLMs
* **LoRA fine-tuning** of Qwen2.5-7B on the 15k training sets (needs a GPU);
  Dinu et al.'s fine-tuned Flan-T5 reached 65.5% / Cov@10 85%.
* **Bigger judges** for the error annotation: the diff-augmented prompt in
  `protorec.llm.categorise_prompt` is model-agnostic; GPT-4-class models
  should approach linguist agreement.
* **Retrieval improvements**: retrieve by sound-correspondence similarity
  (alignment-based) rather than raw edit distance; include the CRF's candidate
  in the prompt ("hints").

## 6. Product / application
* A web demo: *done* (round 3, `protorec.web`); the feedback line that stores
  judgements and corrections: *done* (round 4, `POST /api/feedback`); still
  open: batch upload of a word list (the cognate detector of round 4 would
  assemble the sets first).
* Batch mode over a dictionary: propose etymons for the ~20k RoBoCoP words
  without one, ranked by model agreement (CRF + GRU + Transformer), for
  human review.
