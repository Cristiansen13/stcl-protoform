"""Round 12: SCA inside the chain.

Round 11 showed that on clean concept-slot lists the chain's supervised first stage is level with LexStat
on Purus and Karen and four to six points behind plain SCA on Bai and Lalo, while the chain's second
stage, its one-word-per-language clustering and its reconstructor are where it is ahead.  Round 12 puts
LingPy's alignment inside the chain, at both stages, on the same lists with the same protocol:

  first stage   two more pair features, the SCA distance (sound classes and prosodic weights, List 2014)
                and the LexStat distance (the language-pair scorer of round 11, computed on the whole
                family list without labels), appended to the round-4 features (variants surface_sca,
                nocrf_sca, all_sca); and two unsupervised first stages, the SCA or the LexStat distance
                itself as the pair score (1 - d), clustered by the chain's constrained average linkage at
                a threshold tuned on dev, i.e. LingPy's partition under the one-word-per-language
                constraint (variants sca, lexstat).  The first stage is chosen on dev among the variants,
                as round 8 chose among its three; --force_stage1 fixes one (the SCA partition as the
                first stage, whatever dev says).
  second stage  the same two distances appended to the 21 features of rounds 6-7 (--stage2 dist; the
                first-stage score of the chosen variant is p4 as before); --stage2 none = round 8's.

The distances are the ones LingPy's clustering uses (LexStat._distance_method: overlap mode, gap
penalty -2, the cross-language weights of the LexStat scorer), so the unsupervised first stage at the
round-11 threshold is the round-11 partition with the constraint.  Word level: the round-8 lists of the
five families (--level word).  Morpheme level: the round-10 chain on Burmish and Karen with the distances
between morphemes, a LexStat object over the morphemes (--level morpheme).  ProtoRom (--protorom): the
round-4 detector with the SCA distance (no concept slots, so no LexStat scorer: LingPy's Pairwise
alignment), group-level B-cubed on dev / test as in round 4, no second stage.

    python scripts/sca_chain.py --family purus,karen,bai,lalo,burmish --level word
    python scripts/sca_chain.py --family lalo --level word --stage1 all,sca --force_stage1 sca
    python scripts/sca_chain.py --family burmish,karen --level morpheme
    python scripts/sca_chain.py --protorom
    -> results/families_iter/<family>/sca_<level>[_<force>][_s2none].json, results/protorom/sca_detectors.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cross_slot_scorer as cs  # noqa: E402
import families_cognates as fc  # noqa: E402
import lingpy_baselines as lb  # noqa: E402
import partial_cognates as pc  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
from families_cognates import GRID8, RES8  # noqa: E402
from protorec.cognates import FEATURES, CognateDetector, Word, bcubed, ned, pairwise_eval  # noqa: E402
from protorec.data import DATASETS, LISTREC, read_splits  # noqa: E402

DIST_FEATS = ["sca_dist", "lex_dist"]
# first-stage variant -> (the round-4 feature set it starts from, the distances appended?, the unsupervised score column or None,
#                         concept-slot negatives added to the training pairs?)
VARIANTS = {"all": ("all", False, None, False), "nocrf": ("nocrf", False, None, False), "surface": ("surface", False, None, False),
            "all_sca": ("all", True, None, False), "nocrf_sca": ("nocrf", True, None, False), "surface_sca": ("surface", True, None, False),
            "sca": ("surface", True, "sca_dist", False), "lexstat": ("surface", True, "lex_dist", False),
            "all_cs": ("all", False, None, True), "surface_sca_cs": ("surface", True, None, True), "all_sca_cs": ("all", True, None, True)}
STAGE1_12 = "all,nocrf,surface,surface_sca,all_sca,sca,lexstat"
LINGPY_KW = dict(scale=0.5, factor=0.3, restricted_chars="_T", mode="overlap", gop=-2, restriction="", external_scorer=False)
CFG12 = {"dist": None, "stage2": "dist", "slot_negatives": []}   # read by the detector and the re-split classes, which run_family constructs


# ----------------------------------------------------------------------------- the distances
def sca_pairwise(a: list, b: list) -> float:
    """LingPy's SCA distance of two token sequences outside any wordlist (Pairwise, overlap mode)."""
    from lingpy import Pairwise
    pw = Pairwise(list(a), list(b), merge_vowels=False)
    pw.align(mode="overlap", distance=True)
    return float(pw.alignments[0][2])


def morpheme_entry_wordlist(name: str, langs: list[str]) -> dict:
    """One LingPy entry per morpheme of the family's rows (the round-9 ids), in the concept of its row."""
    D = {0: ["doculect", "concept", "tokens", "wid"]}
    n = 0
    for m in pc.morpheme_rows(name):
        if m["lang"] in langs:
            n += 1
            D[n] = [m["lang"], m["concept"], list(m["tokens"]), pc.word_id(m)]
    return D


class Distances:
    """The SCA and the LexStat distance of any two words of a family, as LingPy's clustering computes
    them (round 11's LexStat object: the scorer from the whole list, no label); memoised by word id."""

    def __init__(self, name: str, langs: list[str], level: str = "word", runs: int = 1000, seed: int = 0):
        D = (morpheme_entry_wordlist if level == "morpheme" else lb.family_wordlist)(name, langs)
        self.n_entries = len(D) - 1
        self.lex = lb.make_lexstat(D, runs, seed)
        self.idx = {self.lex[k, "wid"]: k for k in self.lex}
        self.fn = {m: self.lex._distance_method(m, **LINGPY_KW) for m in ("sca", "lexstat")}
        self.cache: dict[tuple[str, str], list[float]] = {}
        self.n_fallback = 0

    def distance(self, method: str, i: int, j: int) -> float:
        try:
            return float(self.fn[method](i, j))
        except ZeroDivisionError:               # LingPy's own clustering puts 100 here: no alignment column
            return 1.0

    def pair(self, a: Word, b: Word) -> list[float]:
        key = (a.id, b.id) if a.id < b.id else (b.id, a.id)
        v = self.cache.get(key)
        if v is None:
            i, j = self.idx.get(a.id), self.idx.get(b.id)
            if i is None or j is None:          # a word LingPy does not hold: the SCA distance of the forms for both
                d = sca_pairwise(a.tokens, b.tokens)
                v = [d, d]
                self.n_fallback += 1
            else:
                v = [self.distance("sca", i, j), self.distance("lexstat", i, j)]
            self.cache[key] = v
        return v

    def info(self) -> dict:
        return {"n_entries": self.n_entries, "n_pairs_cached": len(self.cache), "n_fallback": self.n_fallback}


class PairwiseDistances:
    """ProtoRom: no concept slots, so no LexStat scorer; the SCA distance of the two forms fills both columns."""

    def __init__(self):
        self.cache: dict[tuple[str, str], list[float]] = {}
        self.n_fallback = 0

    def pair(self, a: Word, b: Word) -> list[float]:
        key = (a.id, b.id) if a.id < b.id else (b.id, a.id)
        v = self.cache.get(key)
        if v is None:
            d = sca_pairwise(a.tokens, b.tokens)
            v = self.cache[key] = [d, d]
        return v

    def info(self) -> dict:
        return {"n_entries": 0, "n_pairs_cached": len(self.cache), "n_fallback": 0}


# ----------------------------------------------------------------------------- the first stage
class DistanceScore:
    """Stands in for the classifier of an unsupervised first stage: the pair score is 1 - the distance."""

    def __init__(self, col: int):
        self.col = col

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        p = np.clip(1.0 - X[:, self.col], 0.0, 1.0)
        return np.stack([1.0 - p, p], axis=1)


class ScaDetector(CognateDetector):
    """The round-4 detector with the two distances as features (variants *_sca) or as the score (sca, lexstat)."""

    def __init__(self, langs, crf=None, feature_set: str = "all", seed: int = 0, dist=None, **kw):
        base, with_dist, unsup, cs = VARIANTS.get(feature_set, (feature_set, False, None, False))
        super().__init__(langs, crf, base, seed, **kw)
        self.variant, self.with_dist, self.unsup, self.cs = feature_set, with_dist, unsup, cs
        self.dist = dist if dist is not None else CFG12["dist"]
        self.n_slot_negatives = 0

    def features(self, a: Word, b: Word) -> list[float]:
        f = super().features(a, b)
        if self.with_dist:
            f = f + self.dist.pair(a, b)
        return f

    def fit(self, train, n_anchor: int = 6000, hard: int = 8, easy: int = 4, verbose=True):
        if self.unsup:                          # nothing to train: the distance is the score
            self.clf = DistanceScore(len(FEATURES) + DIST_FEATS.index(self.unsup))
            return self
        if not self.cs:
            return super().fit(train, n_anchor, hard, easy, verbose)
        return self.fit_with_slot_negatives(train, n_anchor, hard, easy, verbose)

    def fit_with_slot_negatives(self, train, n_anchor, hard, easy, verbose):
        """The round-4 training pairs (positives: every cross-language pair of a training set; negatives: the
        hardest partners by form or reconstruction and random ones) plus the concept-slot negatives of
        CFG12["slot_negatives"]: cross-language pairs of one concept slot with different cognate ids, both
        words of training sets, or one of them a distractor of a slot that holds no held-out set."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        import random
        rng = random.Random(self.seed)
        if self.feature_set != "surface":
            self.pmi.fit(train, self.langs)
        words = self.words_of(train)
        by_set = defaultdict(list)
        for i, w in enumerate(words):
            by_set[w.set_id].append(i)
        X, y = [], []
        for ids in by_set.values():
            for p in range(len(ids)):
                for q in range(p + 1, len(ids)):
                    X.append(self.features(words[ids[p]], words[ids[q]]))
                    y.append(1)
        n_pos = len(y)
        index = defaultdict(list)
        for i, w in enumerate(words):
            index[(w.lang, w.tokens[0])].append(i)
            if w.recon:
                index[(w.lang, "R", w.recon[0])].append(i)
        anchors = rng.sample(range(len(words)), min(n_anchor, len(words)))
        for i in anchors:
            w = words[i]
            cands = set()
            for l in self.langs:
                if l == w.lang:
                    continue
                cands.update(index.get((l, w.tokens[0]), []))
                if w.recon:
                    cands.update(index.get((l, "R", w.recon[0]), []))
            cands = [j for j in cands if words[j].set_id != w.set_id]
            cands.sort(key=lambda j: min(ned(w.tokens, words[j].tokens), ned(w.recon, words[j].recon) if w.recon and words[j].recon else 1.0))
            chosen = cands[:hard]
            for _ in range(easy):
                j = rng.randrange(len(words))
                if words[j].lang != w.lang and words[j].set_id != w.set_id:
                    chosen.append(j)
            for j in chosen:
                X.append(self.features(w, words[j]))
                y.append(0)
        n_r4 = len(y) - n_pos
        recon_cache: dict[tuple[str, str], list] = {}

        def word(sid, lang, toks):
            key = (lang, "".join(toks))
            if key not in recon_cache:
                recon_cache[key] = self.reconstruct_alone(lang, toks)
            return Word(f"{sid}:{lang}:{''.join(toks)}", sid, lang, list(toks), recon_cache[key])
        for sa, la, ta, sb, lb, tb in CFG12["slot_negatives"]:
            X.append(self.features(word(sa, la, ta), word(sb, lb, tb)))
            y.append(0)
        self.n_slot_negatives = len(y) - n_pos - n_r4
        X, y = np.array(X), np.array(y)
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=self.seed,
                                                  categorical_features=[len(FEATURES) - 1]).fit(X, y)
        if verbose:
            print(f"cognate detector [{self.variant}]: {n_pos} positive, {n_r4} round-4 negative and {self.n_slot_negatives} concept-slot "
                  f"negative pairs, {len(words)} words", flush=True)
        return self


# ----------------------------------------------------------------------------- the second stage
def fit12(X, y, seed=0):
    """The round-6 model over every column given (the 21 of rounds 6-7, the 14 of round 10 at the morpheme
    level, and the two distances); a constant when the rows hold one class."""
    if len(y) == 0 or y.min() == y.max():
        return ("const", float(y[0]) if len(y) else 0.0)
    return rc.fit(X, y, list(range(X.shape[1])), seed)


def predict12(model, X):
    if model[0] == "const":
        return np.full(len(X), model[1])
    return rc.predict(model, X)


def distance_columns(words, keys) -> np.ndarray:
    dist = CFG12["dist"]
    return np.array([dist.pair(words[i], words[j]) for i, j in keys], dtype=float).reshape(len(keys), len(DIST_FEATS))


def extra_columns(rs, sp: str, keys) -> np.ndarray:
    """The second-stage columns of round 12: the two distances (--stage2 dist) and, with --stage2 dist_all, the
    probability of the round-8 detector with every feature (surface, PMI, CRF agreement) for the pair, which the
    chain loses when the first stage is the SCA distance."""
    words = rs.state[sp]["words"]
    cols = [distance_columns(words, keys)]
    if CFG12["stage2"] == "dist_all":
        p_all = rs.state[sp]["p_all"]
        cols.append(np.array([p_all.get((i, j) if i < j else (j, i), 0.0) for i, j in keys], dtype=float).reshape(len(keys), 1))
    return np.hstack(cols)


class AllProbsMixin:
    """After the first stage, the probabilities of the round-8 'all' detector for every cross-language pair of a
    concept slot of the dev and test lists (st['p_all']), for the dist_all second stage."""

    def all_probs(self, a):
        if CFG12["stage2"] != "dist_all":
            return
        det = ScaDetector(self.langs, crf=self.crf, feature_set="all").fit(self.splits["train"], n_anchor=a.anchors, verbose=False)
        for sp in ("dev", "test"):
            st = self.state[sp]
            words, concept_of = self.word_list(det, self.sets_of(sp, a), not a.no_distractors)
            assert [w.id for w in words] == [w.id for w in st["words"]]
            st["p_all"] = {(i, j) if i < j else (j, i): p for (i, j), p in fc.concept_pair_probs(det, words, concept_of).items()}


class ScaResplit(AllProbsMixin, fc.Resplit):
    """Round 8's re-split with a forced first stage, the concept-slot negatives of the *_cs variants, and the
    distances (and the round-8 detector's probability) in the second stage."""

    def slot_negatives(self) -> list[tuple]:
        """Cross-language pairs of one concept slot with different cognate ids that no dev / test list of this
        re-split holds: both words of training sets (any slot), or a training-set word and a distractor of a
        slot without a held-out set (the distractors of the held-out slots are the dev / test lists' own)."""
        train_ids = {s.id for s in self.splits["train"]}
        held = {s.id for sp in ("dev", "test") for s in self.splits[sp]}
        by_c = defaultdict(list)
        for (sid, doc), (c, toks) in self.rows.items():
            if doc != self.proto and doc in self.langs:
                by_c[c].append((sid, doc, toks))
        out = []
        for c, items in by_c.items():
            has_held = any(sid in held for sid, _, _ in items)
            for i in range(len(items)):
                sa, la, ta = items[i]
                for j in range(i + 1, len(items)):
                    sb, lb, tb = items[j]
                    if la == lb or sa == sb:
                        continue
                    both_train = sa in train_ids and sb in train_ids
                    one_train = (sa in train_ids and sb not in self.kept) or (sb in train_ids and sa not in self.kept)
                    if both_train or (one_train and not has_held):
                        out.append((sa, la, ta, sb, lb, tb))
        return out

    def first_stage(self, a):
        CFG12["slot_negatives"] = self.slot_negatives() if any(VARIANTS.get(fs, (0, 0, 0, False))[3] for fs in a.stage1.split(",")) else []
        super().first_stage(a)
        for fs in a.stage1.split(","):
            self.stage1[fs]["n_slot_negatives"] = len(CFG12["slot_negatives"]) if VARIANTS.get(fs, (0, 0, 0, False))[3] else 0
        CFG12["slot_negatives"] = []
        self.all_probs(a)

    def choose_stage1(self, a) -> str:
        return a.force_stage1 or super().choose_stage1(a)

    def featurise(self, sp: str, a):
        keys, X, y, cr = super().featurise(sp, a)
        if CFG12["stage2"] != "none":
            X = np.hstack([X, extra_columns(self, sp, keys)])
        return keys, X, y, cr


class ScaMorphResplit(AllProbsMixin, cs.ScoredResplit):
    """Round 10's re-split (morpheme level) with the same additions."""

    def first_stage(self, a):
        super().first_stage(a)
        self.all_probs(a)

    def choose_stage1(self, a) -> str:
        return a.force_stage1 or super().choose_stage1(a)

    def featurise(self, sp: str, a):
        keys, X, y, cr = super().featurise(sp, a)
        if CFG12["stage2"] != "none":
            X = np.hstack([X, extra_columns(self, sp, keys)])
        return keys, X, y, cr


def morpheme_aggregates(out: dict, a) -> None:
    """The round-9/10 means over the re-splits (as cross_slot_scorer.main adds them)."""
    rows = list(out["resplits"].values())
    m = out["mean"]
    for k in ("exact_first", "word_acc_first", "n_multi_sets", "n_cross_slot_sets"):
        m[f"it0_{k}"] = fc.mean_sd([x["test"][0][k] for x in rows])
        m[f"final_{k}"] = fc.mean_sd([x["test_final"][k] for x in rows])
    m["gold_word_acc_first"] = fc.mean_sd([x["gold"]["test"]["word_acc_first"] for x in rows])
    m["n_first_words"] = fc.mean_sd([x["stage1"]["all"]["test"]["n_first_words"] for x in rows])
    for fs in a.stage1.split(","):
        m["stage1"][fs]["exact_first"] = fc.mean_sd([x["stage1"][fs]["test"]["exact_first"] for x in rows])
        for k in ("recall_cross", "recall_same", "recall_all"):
            m["stage1"][fs][f"cand_{k}"] = fc.mean_sd([x["stage1"][fs]["test"]["candidates"][k] for x in rows])

    def agg_kinds(when):
        hs = [(r["test"][0] if when == "it0" else r["test_final"])["pairs_by_kind"] for r in rows]
        return {kind: {k: fc.mean_sd([h[kind][k] for h in hs]) for k in ("precision", "recall", "f1", "n_gold", "n_pred")}
                for kind in ("in_slot", "cross_slot", "same_language")}
    m["pairs_by_kind"] = {"it0": agg_kinds("it0"), "final": agg_kinds("final")}


# ----------------------------------------------------------------------------- ProtoRom: the round-4 detector
def run_protorom(a) -> dict:
    """The round-4 protocol (scripts/run_cognates.py) with the SCA distance: detectors trained on the training
    sets, candidates by the round-4 blocking, thresholds on dev, B-cubed at the etymon-group level."""
    info = DATASETS[a.dataset]
    langs = info["langs"]
    splits = read_splits(a.dataset)
    with open(a.crf, "rb") as f:
        crf = pickle.load(f)
    CFG12["dist"] = PairwiseDistances()
    out = {"dataset": a.dataset, "grid": GRID8, "detectors": {}, "round": 12}
    for fs in a.stage1.split(","):
        t0 = time.time()
        det = ScaDetector(langs, crf=crf, feature_set=fs).fit(splits["train"][:a.limit] if a.limit else splits["train"], n_anchor=a.anchors, verbose=False)
        res = {"variant": fs, "train_seconds": time.time() - t0}
        for sp in ("dev", "test"):
            sets = splits[sp][:a.limit] if a.limit else splits[sp]
            words = det.words_of(sets)
            t1 = time.time()
            probs = det.pair_probs(words)
            if sp == "dev":
                pw = {t: pairwise_eval(words, probs, t) for t in GRID8}
                res["threshold_pairwise"] = max(GRID8, key=lambda t: pw[t]["f1"])
                tuned = det.tune(words, probs, GRID8, per_lang=(1,))
                res["threshold_cluster"] = tuned["threshold"]
            clusters = det.cluster(words, probs, res["threshold_cluster"], 1)
            res[sp] = {"n_words": len(words), "seconds": time.time() - t1, "pairwise": pairwise_eval(words, probs, res["threshold_pairwise"]),
                       "clustering": bcubed(words, clusters)}
            print(f"[protorom {fs}] {sp}: pairwise F1 {res[sp]['pairwise']['f1']:.1f} (P {res[sp]['pairwise']['precision']:.1f} "
                  f"R {res[sp]['pairwise']['recall']:.1f}, candidate recall {res[sp]['pairwise']['candidate_recall']:.1f}); "
                  f"B3F {res[sp]['clustering']['f']:.1f} (P {res[sp]['clustering']['p']:.1f} R {res[sp]['clustering']['r']:.1f}), "
                  f"exact {res[sp]['clustering']['exact_sets']:.1f}% (threshold {res['threshold_cluster']})  [{time.time() - t0:.0f}s]", flush=True)
        out["detectors"][fs] = res
    out["dist"] = CFG12["dist"].info()
    return out


def run_protorom_assemble(a) -> dict:
    """The SCA distance as the first stage of the ProtoRom chain: the dev and test word lists clustered by
    1 - d under the round-4 blocking and the one-word-per-language constraint at a threshold tuned on dev,
    written as iterate_cognates.assemble writes the round-4 assembly (data/<iter>/{dev,test}.jsonl, the pair
    scores in results/protorom_iter/pairs_<split><suffix>.json), for reassemble_cognates.py --iter --pairs."""
    import shutil
    from iterate_cognates import make_set
    from protorec.data import DATA
    info = DATASETS[a.dataset]
    splits = read_splits(a.dataset)
    CFG12["dist"] = PairwiseDistances()
    det = ScaDetector(info["langs"], feature_set="sca").fit([])
    out_dir = DATA / a.iter
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / a.dataset / "train.jsonl", out_dir / "train.jsonl")
    report = {"dataset": a.dataset, "iter": a.iter, "pairs": a.pairs, "grid": GRID8}
    thr = None
    for sp in ("dev", "test"):
        t0 = time.time()
        words = det.words_of(splits[sp])
        probs = det.pair_probs(words)
        if sp == "dev":
            thr = det.tune(words, probs, GRID8, per_lang=(1,))["threshold"]
            report["threshold"] = thr
        clusters = det.cluster(words, probs, thr, 1)
        targets = {fc.group_of(s): s.target for s in splits[sp]}
        tokens_of = {w.id: w.tokens for w in words}
        sets = [make_set(f"sca{k}", [words[i].id for i in c], tokens_of, targets) for k, c in enumerate(clusters)]   # new ids: no round-0 preload
        with open(out_dir / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for s in sets:
                f.write(s.to_json() + "\n")
        (fc.ic.ITER / f"pairs_{sp}{a.pairs}.json").write_text(json.dumps({f"{words[i].id}|{words[j].id}": round(p, 4) for (i, j), p in probs.items()}),
                                                             encoding="utf-8")
        b = bcubed(words, clusters)
        report[sp] = {"n_words": len(words), "n_sets": len(sets), "n_pairs": len(probs), "seconds": time.time() - t0, **b}
        print(f"[protorom sca assembly] {sp}: {len(words)} words -> {len(sets)} sets at {thr}, B3F {b['f']:.1f} (P {b['p']:.1f} R {b['r']:.1f}), "
              f"exact {b['exact_sets']:.1f}%  [{time.time() - t0:.0f}s]", flush=True)
    return report


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="purus", help="one of " + ",".join(LISTREC) + ", or a comma-separated list")
    ap.add_argument("--level", default="word", choices=["word", "morpheme"])
    ap.add_argument("--protorom", action="store_true", help="the round-4 detector on ProtoRom with the SCA distance (no second stage)")
    ap.add_argument("--protorom_assemble", action="store_true", help="write the SCA first-stage assembly of ProtoRom for reassemble_cognates.py")
    ap.add_argument("--iter", default="protorom_iter_sca", help="with --protorom_assemble: the dataset name of the assembled dev / test sets")
    ap.add_argument("--pairs", default="_sca", help="with --protorom_assemble: the suffix of the pair files")
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--crf", default="results/protorom_raw/classic/crf.pkl")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    ap.add_argument("--stage1", default=STAGE1_12, help="first-stage variants (chosen on dev) among " + ",".join(VARIANTS))
    ap.add_argument("--force_stage1", default=None, help="use this variant whatever dev says (e.g. sca: the SCA partition as the first stage)")
    ap.add_argument("--stage2", default="dist", choices=["dist", "dist_all", "none"],
                    help="the distances in the second stage (dist), plus the round-8 detector's probability of the pair (dist_all), or round 8's features only")
    ap.add_argument("--runs", type=int, default=1000, help="permutations of the LexStat scorer")
    ap.add_argument("--pool", default="all", choices=["same", "all"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--agree", type=float, default=0.2)
    ap.add_argument("--max_iter", type=int, default=3)
    ap.add_argument("--no_distractors", action="store_true")
    ap.add_argument("--block", default="morpheme", choices=["concept", "morpheme"], help="morpheme level: the round-9 block")
    ap.add_argument("--max_per_lang", type=int, default=4)
    ap.add_argument("--same_ned", type=float, default=0.5)
    ap.add_argument("--feats", default="all", help="morpheme level: the round-10 feature groups")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sets of dev and test")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.resplits = [int(x) for x in a.resplits.split(",")]
    assert "all" in a.stage1.split(","), "the 'all' variant must be among --stage1 (the round-8 bookkeeping reads it)"
    assert a.force_stage1 is None or a.force_stage1 in a.stage1.split(",")
    CFG12["stage2"] = a.stage2
    if a.protorom_assemble:
        report = run_protorom_assemble(a)
        (fc.ic.RES / "protorom" / "sca_assemble.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return
    if a.protorom:
        a.stage1 = a.stage1 if a.stage1 != STAGE1_12 else "all,nocrf,surface,surface_sca,all_sca,sca"
        out = run_protorom(a)
        (fc.ic.RES / "protorom").mkdir(exist_ok=True)
        path = fc.ic.RES / "protorom" / (a.tag or ("sca_detectors" + ("_limit" if a.limit else "")))
        Path(str(path) + ".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return
    a.oracle = None
    a.same = a.level == "morpheme"
    a.concepts = a.level == "word" or a.block == "concept"
    if a.tag is None:
        a.tag = f"sca_{a.level}" + (f"_{a.force_stage1}" if a.force_stage1 else "") + {"dist": "", "none": "_s2none", "dist_all": "_s2all"}[a.stage2] + ("_limit" if a.limit else "")
    fc.CognateDetector = pc.CognateDetector = ScaDetector
    fc.fit8, fc.predict8 = fit12, predict12
    if a.level == "morpheme":
        pc.CFG.update(same=a.same, mpl=a.max_per_lang if a.same else 1)
        cs.CFG10["cols"] = cs.select_cols(a.feats)
        fc.Resplit, fc.tune_pooled, fc.fmt = ScaMorphResplit, pc.tune_pooled9, pc.fmt9
    else:
        fc.Resplit = ScaResplit
    for name in a.family.split(","):
        t0 = time.time()
        _, langs = fc.load_family_splits(name, a.resplits[0])
        CFG12["dist"] = Distances(name, langs, a.level, a.runs, a.seed)
        print(f"[{name}] LingPy scorer over {CFG12['dist'].n_entries} {a.level} entries in {time.time() - t0:.0f}s", flush=True)
        out = fc.run_family(name, a)
        if a.level == "morpheme":
            morpheme_aggregates(out, a)
            out.update({"block": a.block, "same": a.same, "max_per_lang": a.max_per_lang, "same_ned": a.same_ned, "feats": a.feats})
        out.update({"round": 12, "level": a.level, "stage1_variants": a.stage1, "force_stage1": a.force_stage1, "stage2": a.stage2,
                    "runs": a.runs, "dist": CFG12["dist"].info(),
                    "columns": (rc.FEATS + (cs.R10_FEATS if a.level == "morpheme" else []) + (DIST_FEATS if a.stage2 != "none" else [])
                                + (["p_all"] if a.stage2 == "dist_all" else []))})
        d = RES8 / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        m = out["mean"]
        s1 = ", ".join(f"{fs} {m['stage1'][fs]['f']['mean']:.1f}" for fs in a.stage1.split(","))
        print(f"== {name} [{a.tag}] first stages (test B3F): {s1}; chosen {m['chosen']}; "
              f"distances {out['dist']['n_pairs_cached']} pairs ({out['dist']['n_fallback']} outside LingPy)", flush=True)


if __name__ == "__main__":
    main()
