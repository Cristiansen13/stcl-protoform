"""Round 13: a first stage trained on the lists it is run on, chosen by the words it lets the chain reconstruct.

Round 12 left two findings.  (1) The supervised first stage cannot combine LingPy's distances with its own
features: its training pairs (every pair of a training set as positives, the hardest partners by form or
reconstruction and random words of the whole vocabulary as negatives) are not the pairs it is run on, the
cross-language pairs of one concept slot.  (2) The words reconstructed do not follow the B-cubed F: the SCA
distance alone is the best first stage by B3F and loses words on Bai and Karen, because it splits
regular-but-divergent sets that the CRF agreement joins.

Round 13 answers both on the five List families (word level, the round-8 protocol, the round-12 second stage):

  slot training   the training split turned into concept-slot word lists exactly like dev and test (the words
                  of the training sets of every concept, plus the distractors of that concept when no held-out
                  set shares it, so that no dev / test word is seen); every cross-language pair of a slot is a
                  training pair, labelled by the cognate id.  Features: the round-4 ones (surface, PMI, CRF
                  agreement) and the SCA and LexStat distances of round 12, one gradient-boosting model.
  out of fold     the CRF and the PMI scorer are trained on the training sets, so on training pairs the CRF
                  agreement is near-perfect and the model learns to trust it more than it deserves at test
                  time.  Variants with out-of-fold features: K folds by concept slot; the words of a slot get
                  their reconstruction from a CRF, and their pair their PMI from a scorer, trained on the other
                  folds.  At test time the full CRF and PMI are used, as before.
  words objective --select words: the threshold of every first-stage variant and the variant itself are chosen
                  by the dev word accuracy of the assembly they produce (every candidate assembly decoded;
                  ties to the dev B3F); --select bcubed is round 8 / 12's rule.

Variants (first stage, chosen on dev among --stage1):
  all, sca                 round 8's detector and round 12's SCA distance alone (references)
  slot_surface             slot-trained, surface + distances
  slot_nocrf               slot-trained, surface + PMI (out of fold) + distances
  slot                     slot-trained, surface + PMI + CRF agreement (both out of fold) + distances
  slot_is                  as slot with the in-sample CRF and PMI (the ablation of the out-of-fold features)

    python scripts/slot_chain.py --family bai,karen --select words
    python scripts/slot_chain.py --family purus,karen,bai,lalo,burmish --select bcubed --tag r13_bcubed
    -> results/families_iter/<family>/<tag>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
import sca_chain as sc  # noqa: E402
from families_cognates import GRID8, RES8, concept_pair_probs, gold_word_id, topk_pairs, tune_pooled  # noqa: E402
from iterate_cognates import Gold, make_set  # noqa: E402
from protorec.classic import CRFReconstructor  # noqa: E402
from protorec.cognates import FEATURES, PMIScorer, Word, bcubed, group_of, pairwise_eval  # noqa: E402
from protorec.data import CognateSet, LISTREC  # noqa: E402

# slot-trained variants: (round-4 base feature set, out-of-fold CRF / PMI?)
SLOT13 = {"slot_surface": ("surface", False), "slot_nocrf": ("nocrf", True), "slot": ("all", True), "slot_is": ("all", False)}
for _v, (_base, _) in SLOT13.items():
    sc.VARIANTS[_v] = (_base, True, None, False)        # the distances appended, supervised, no round-12 slot negatives
STAGE1_13 = "all,sca,slot_surface,slot_nocrf,slot,slot_is"
CFG13 = {"slot_lists": [], "set_concept": {}, "folds": 5, "fold_models": {}, "workers": 1, "train_report": {}}


def concept_fold(concept: str, k: int) -> int:
    return zlib.crc32(concept.encode("utf-8")) % k


# ----------------------------------------------------------------------------- the slot-trained detector
class SlotDetector(sc.ScaDetector):
    """Round 12's detector; the slot variants are trained on the concept-slot pairs of the training split."""

    def fit(self, train, n_anchor: int = 6000, hard: int = 8, easy: int = 4, verbose=True):
        if self.variant not in SLOT13:
            return super().fit(train, n_anchor, hard, easy, verbose)
        return self.fit_slot(train, verbose)

    def fold_models(self, train, k: int):
        """The CRF and the PMI scorer trained on the training sets of the other concept folds (shared by the
        variants of one re-split)."""
        key = (k, self.feature_set != "surface", self.feature_set == "all")
        got = CFG13["fold_models"].get(k, {})
        need_pmi, need_crf = key[1], key[2]
        if (need_pmi and "pmi" not in got) or (need_crf and "crf" not in got):
            K = CFG13["folds"]
            sets_k = [s for s in train if concept_fold(CFG13["set_concept"].get(s.id, s.id), K) != k]
            if need_pmi and "pmi" not in got:
                got["pmi"] = PMIScorer().fit(sets_k, self.langs)
            if need_crf and "crf" not in got:
                t0 = time.time()
                got["crf"] = CRFReconstructor(self.langs, workers=CFG13["workers"]).fit(sets_k, verbose=False)
                got["crf_seconds"] = time.time() - t0
            CFG13["fold_models"][k] = got
        return got

    def fit_slot(self, train, verbose=True):
        from sklearn.ensemble import HistGradientBoostingClassifier
        base, oof = SLOT13[self.variant]
        if base != "surface":
            self.pmi.fit(train, self.langs)                 # the scorer used at test time: every training set
        full_pmi, K = self.pmi, CFG13["folds"]
        X, y, n_slots = [], [], 0
        rep = {"n_pairs": 0, "n_pos": 0, "recon_acc_words": 0, "recon_right": 0}
        for concept, items in CFG13["slot_lists"]:
            if len({lang for _, lang, _ in items}) < 2:
                continue
            n_slots += 1
            k = concept_fold(concept, K)
            fm = self.fold_models(train, k) if oof else {}
            crf = fm.get("crf") if oof else self.crf
            words = []
            for sid, lang, toks in items:
                recon = []
                if base == "all" and crf is not None and lang in crf.models:
                    recon = crf.predict_lang(CognateSet(id="w", target=[], daughters={lang: list(toks)}), lang)[0]
                words.append(Word(f"{sid}:{lang}:{''.join(toks)}", sid, lang, list(toks), recon))
            if base != "surface":
                self.pmi = fm["pmi"] if oof else full_pmi
            for p in range(len(words)):
                for q in range(p + 1, len(words)):
                    if words[p].lang == words[q].lang:
                        continue
                    X.append(self.features(words[p], words[q]))
                    y.append(int(words[p].set_id == words[q].set_id))
        self.pmi = full_pmi
        X, y = np.array(X), np.array(y)
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=self.seed,
                                                  categorical_features=[len(FEATURES) - 1]).fit(X, y)
        rep.update(n_pairs=int(len(y)), n_pos=int(y.sum()), n_slots=n_slots, oof=oof,
                   crf_seconds=sum(m.get("crf_seconds", 0.0) for m in CFG13["fold_models"].values()))
        CFG13["train_report"][self.variant] = rep
        if verbose:
            print(f"slot detector [{self.variant}]: {rep['n_pairs']} concept-slot pairs ({rep['n_pos']} cognate) in {n_slots} slots"
                  f"{', out-of-fold CRF / PMI' if oof else ''}", flush=True)
        return self


# ----------------------------------------------------------------------------- the re-split
class SlotResplit(sc.ScaResplit):
    """Round 12's re-split with the slot-trained first stages and the words objective for the first-stage choice."""

    def slot_lists(self) -> list[tuple[str, list[tuple]]]:
        """Per concept: the words of the training sets, and the distractors of the concept (cognate ids without a
        reconstructable set) when no dev / test set shares the concept."""
        train_ids = {s.id for s in self.splits["train"]}
        held = {s.id for sp in ("dev", "test") for s in self.splits[sp]}
        by_c = defaultdict(list)
        for (sid, doc), (c, toks) in self.rows.items():
            if doc != self.proto and doc in self.langs:
                by_c[c].append((sid, doc, toks))
        out = []
        for c in sorted(by_c):
            items = by_c[c]
            has_held = any(sid in held for sid, _, _ in items)
            keep = [(sid, doc, toks) for sid, doc, toks in items if sid in train_ids or (sid not in self.kept and not has_held)]
            if keep:
                out.append((c, sorted(keep)))
        return out

    def assembly_words(self, sp: str, a, words, clusters) -> tuple[float, dict]:
        """The word accuracy of an assembly of the dev / test list (every set decoded by the family's reconstructor)."""
        sets = self.sets_of(sp, a)
        tokens_of = {w.id: w.tokens for w in words}
        targets = {group_of(s): s.target for s in sets}
        asm = [make_set(f"sel{k}", [words[i].id for i in c], tokens_of, targets) for k, c in enumerate(clusters)]
        ev = Gold(sets).evaluate(asm, self.dec.decode(asm))
        return ev["word_acc"], ev

    def first_stage(self, a):
        t0 = time.time()
        CFG13["fold_models"], CFG13["train_report"] = {}, {}
        CFG13["slot_lists"] = self.slot_lists()
        CFG13["set_concept"] = {s.id: self.rows[(s.id, l)][0] for s in self.splits["train"] for l in s.daughters
                                if (s.id, l) in self.rows}
        sc.CFG12["slot_negatives"] = []
        self.stage1, cand = {}, {}
        for fs in a.stage1.split(","):
            det = fc.CognateDetector(self.langs, crf=self.crf, feature_set=fs).fit(self.splits["train"], n_anchor=a.anchors, verbose=False)
            rep = {"seconds_fit": time.time() - t0, "train": CFG13["train_report"].get(fs)}
            lists = {}
            for sp in ("dev", "test"):
                words, concept_of = self.word_list(det, self.sets_of(sp, a), not a.no_distractors)
                lists[sp] = (words, concept_of, concept_pair_probs(det, words, concept_of))
            words, concept_of, probs = lists["dev"]
            thr_b, _, tpair, _ = tune_pooled(det, [(words, probs, [True] * len(words))])
            thr, by_t = thr_b, {}
            if a.select == "words":
                for t in GRID8:
                    cl = det.cluster(words, probs, t, 1)
                    acc, _ = self.assembly_words("dev", a, words, cl)
                    by_t[t] = {"word_acc": acc, "f": bcubed(words, cl)["f"]}
                thr = max(GRID8, key=lambda t: (round(by_t[t]["word_acc"], 6), round(by_t[t]["f"], 6), -abs(t - thr_b)))
            for sp in ("dev", "test"):
                words, concept_of, probs = lists[sp]
                sets = self.sets_of(sp, a)
                clusters = det.cluster(words, probs, thr, 1)
                groups_kept = {group_of(s): frozenset(gold_word_id(s, l) for l in s.daughters if l in self.langs and s.daughters[l]) for s in sets}
                rep[sp] = {"n_words": len(words), "n_kept_words": sum(w.set_id in self.kept for w in words), "n_gold_sets": len(sets),
                           "n_candidates": len(probs), "threshold": thr, "threshold_bcubed": thr_b, "threshold_pairwise": tpair,
                           "pairwise": pairwise_eval(words, probs, tpair), **bcubed(words, clusters),
                           "exact_kept": 100 * sum(frozenset(words[i].id for i in c) in set(groups_kept.values()) for c in clusters) / max(1, len(groups_kept))}
                if sp == "dev":
                    rep[sp]["word_acc"] = by_t[thr]["word_acc"] if by_t else self.assembly_words("dev", a, words, clusters)[0]
                    rep[sp]["word_acc_by_threshold"] = {str(t): v for t, v in by_t.items()}
                else:
                    rep[sp]["word_acc"] = self.assembly_words("test", a, words, clusters)[0]
                    if thr != thr_b:            # the test words at the B3F threshold too: the effect of the objective
                        rep[sp]["word_acc_at_bcubed_threshold"] = self.assembly_words("test", a, words, det.cluster(words, probs, thr_b, 1))[0]
                cand[(fs, sp)] = (det, words, concept_of, probs, clusters, groups_kept)
            rep["seconds"] = time.time() - t0
            t0 = time.time()
            self.stage1[fs] = rep
            print(f"  [{self.dataset}] {fs}: dev B3F {rep['dev']['f']:.1f} words {rep['dev']['word_acc']:.1f} (thr {thr}, B3F thr {thr_b}); "
                  f"test B3F {rep['test']['f']:.1f} words {rep['test']['word_acc']:.1f}  [{rep['seconds']:.0f}s]", flush=True)
        best_fs = self.choose_stage1(a)
        self.stage1["chosen"] = best_fs
        for sp in ("dev", "test"):
            det, words, concept_of, probs, clusters, groups_kept = cand[(best_fs, sp)]
            sets = self.sets_of(sp, a)
            st = self.state[sp] = {"det": det, "words": words, "idx": {w.id: i for i, w in enumerate(words)},
                                   "tokens_of": {w.id: w.tokens for w in words}, "targets": {group_of(s): s.target for s in sets},
                                   "gold": Gold(sets), "concept_of": concept_of, "groups": {w.set_id for w in words}, "groups_kept": groups_kept,
                                   "pairs4": {f"{words[i].id}|{words[j].id}": p for (i, j), p in topk_pairs(words, probs, a.topk).items()},
                                   "threshold": self.stage1[best_fs]["dev"]["threshold"], "threshold_pairwise": self.stage1[best_fs]["dev"]["threshold_pairwise"],
                                   "deriv_cache": {}, "ok_at": {}, "probs": probs}
            st["sets"] = [make_set(f"auto{k}", [words[i].id for i in c], st["tokens_of"], st["targets"]) for k, c in enumerate(clusters)]
        self.all_probs(a)

    def choose_stage1(self, a) -> str:
        if a.force_stage1:
            return a.force_stage1
        if a.select == "words":
            return max(a.stage1.split(","), key=lambda fs: (round(self.stage1[fs]["dev"]["word_acc"], 6), round(self.stage1[fs]["dev"]["f"], 6)))
        return max(a.stage1.split(","), key=lambda fs: (round(self.stage1[fs]["dev"]["f"], 6), fs == "all"))


def summarise(out: dict, variants: list[str]) -> None:
    rows = list(out["resplits"].values())
    m = out["mean"]
    for fs in variants:
        m["stage1"][fs]["word_acc"] = fc.mean_sd([x["stage1"][fs]["test"]["word_acc"] for x in rows])
        m["stage1"][fs]["dev_word_acc"] = fc.mean_sd([x["stage1"][fs]["dev"]["word_acc"] for x in rows])
        m["stage1"][fs]["word_acc_at_bcubed_threshold"] = fc.mean_sd([x["stage1"][fs]["test"].get("word_acc_at_bcubed_threshold", x["stage1"][fs]["test"]["word_acc"]) for x in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="bai", help="one of " + ",".join(LISTREC) + ", or a comma-separated list")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    ap.add_argument("--stage1", default=STAGE1_13, help="first-stage variants among " + ",".join(sc.VARIANTS))
    ap.add_argument("--force_stage1", default=None)
    ap.add_argument("--select", default="words", choices=["words", "bcubed"], help="the first-stage threshold and variant: by dev words right or dev B3F")
    ap.add_argument("--stage2", default="dist", choices=["dist", "dist_all", "none"])
    ap.add_argument("--folds", type=int, default=5, help="concept folds of the out-of-fold CRF / PMI")
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--pool", default="all", choices=["same", "all"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--agree", type=float, default=0.2)
    ap.add_argument("--max_iter", type=int, default=3)
    ap.add_argument("--no_distractors", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sets of dev and test")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.resplits = [int(x) for x in a.resplits.split(",")]
    variants = a.stage1.split(",")
    assert "all" in variants, "the 'all' variant must be among --stage1 (the round-8 bookkeeping reads it)"
    assert a.force_stage1 is None or a.force_stage1 in variants
    a.oracle, a.same, a.concepts, a.level = None, False, True, "word"
    a.tag = a.tag or (f"r13_{a.select}" + (f"_{a.force_stage1}" if a.force_stage1 else "") + ("_limit" if a.limit else ""))
    CFG13["folds"], CFG13["workers"] = a.folds, a.threads
    sc.CFG12["stage2"] = a.stage2
    fc.CognateDetector = SlotDetector
    fc.fit8, fc.predict8 = sc.fit12, sc.predict12
    fc.Resplit = SlotResplit
    for name in a.family.split(","):
        t0 = time.time()
        _, langs = fc.load_family_splits(name, a.resplits[0])
        sc.CFG12["dist"] = sc.Distances(name, langs, "word", a.runs, a.seed)
        print(f"[{name}] LingPy scorer over {sc.CFG12['dist'].n_entries} entries in {time.time() - t0:.0f}s", flush=True)
        out = fc.run_family(name, a)
        summarise(out, variants)
        out.update({"round": 13, "level": "word", "select": a.select, "stage1_variants": a.stage1, "force_stage1": a.force_stage1,
                    "stage2": a.stage2, "folds": a.folds, "runs": a.runs, "dist": sc.CFG12["dist"].info(),
                    "columns": rc.FEATS + (sc.DIST_FEATS if a.stage2 != "none" else []) + (["p_all"] if a.stage2 == "dist_all" else [])})
        d = RES8 / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        m = out["mean"]
        s1 = ", ".join(f"{fs} {m['stage1'][fs]['f']['mean']:.1f}/{m['stage1'][fs]['word_acc']['mean']:.1f}" for fs in variants)
        print(f"== {name} [{a.tag}] first stages (test B3F / words): {s1}; chosen {m['chosen']}; "
              f"chain words {m['it0_word_acc']['mean']:.2f} -> {m['final_word_acc']['mean']:.2f} (gold {m['gold_word_acc']['mean']:.2f})", flush=True)


if __name__ == "__main__":
    main()
