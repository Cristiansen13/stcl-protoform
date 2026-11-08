"""Round 8: cognate detection and cognate-set assembly on the five List, Forkel & Hill (2022) families
(Bai, Burmish, Karen, Lalo, Purus) with the second-stage re-assembly of rounds 6-7, on every random
re-split <family>_r<k>, end to end: from the held-out word list to the reconstructed proto-forms.

What differs from ProtoRom.  (1) The gold group is the cognate id, not the proto-form: the proto-forms
of these data are coarse (Proto-Lalo *a¹ stands for 'horse', 'goat', 'rain', ...), so grouping by the
proto-form would merge homophonous morphemes.  (2) A word is (cognate id, language, form) and carries
the concept of its source row.  The dev and test word lists hold the words of the held-out cognate sets
*and the distractors*: every word of the source word list in one of their concept slots whose cognate
set has no proto-form or fewer than two reflexes (the sets the reconstruction task leaves out; they
never enter any training).  Without the distractors the concept slots of these data hold almost only
cognates.  (3) With --concepts the detection is blocked on the concept: only words of one concept slot
can be cognate, the setting of lexicostatistical word lists (LexStat); without it the task is the
ProtoRom one (any two words of two languages, blocked on surface or reconstruction similarity).  (4) The
first-stage feature set (surface / + PMI / + CRF agreement) is chosen on dev.  (5) The reconstructor is
the family's own GRU + Transformer ensemble with test-time augmentation and CRF re-ranking (round 4),
no lexicon.  (6) The second stage is trained on the dev word list of the same re-split (--pool same:
20-125 sets) or on the dev word lists of all re-splits of the family without the groups of the test
word list it is applied to (--pool all); thresholds and the number of iterations are chosen on those dev
lists out of fold, as in round 6.  (7) The second-stage candidates are the first-stage pairs capped at
the top-k partners of a word per language (--topk), plus the structural candidates of round 6.

    python scripts/families_cognates.py --family purus --concepts --pool all
    -> results/families_iter/<family>/<tag>.json (per re-split histories and means),
       results/families_iter/<family>_r<k>/sets_test_<tag>.jsonl (the final test assembly, reconstructed),
       results/families_iter/<family>_r<k>/decode_cache.jsonl (shared by all runs on that re-split)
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
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_cognates as ic  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
from iterate_cognates import Decoder, Gold, make_set, wid_parts  # noqa: E402
from protorec.cognates import CognateDetector, Word, bcubed, group_of, pairwise_eval  # noqa: E402
from protorec.data import EXTERNAL, LISTREC, LISTREC_LANGS, read_splits  # noqa: E402
from reassemble_cognates import GRID, SetView, candidate_pairs, candidate_recall, featurise, fold_of, partition_delta  # noqa: E402

RES8 = ic.RES / "families_iter"
GRID8 = [0.01, 0.02, 0.03] + GRID        # the first-stage probabilities of these families sit low: a finer bottom


# ----------------------------------------------------------------------------- the data
def parse_rows(name: str) -> dict[tuple[str, str], tuple[str, list[str]]]:
    """(cognate set id, doculect) -> (concept, tokens) of the source row the word is taken from: the first
    row of that cognate id and doculect with a non-empty morpheme, normalised as the loader does it."""
    file, _ = LISTREC[name]
    path = EXTERNAL / "listrec" / "supervised-reconstruction-paper" / "data" / f"{file}.tsv"
    df = pd.read_csv(path, sep="\t", keep_default_na=False, encoding="utf-8", dtype=str)
    out: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for _, r in df.iterrows():
        cogids = str(r["COGIDS"]).split()
        morphs: list[list[str]] = [[] for _ in cogids]
        k = 0
        for t in str(r["TOKENS"]).split():
            if t == "+":
                k += 1
                continue
            if k < len(morphs):
                morphs[k].append(t.split("/")[-1] if "/" in t and len(t) > 1 else t)
        for cid, m in zip(cogids, morphs):
            if m:
                out.setdefault((f"{name}{cid}", str(r["DOCULECT"])), (str(r["CONCEPT"]), m))
    return out


def load_family_splits(name: str, r: int):
    """The re-split with the cognate id as the gold group (the loader's 'etymon' is dropped, so group_of
    falls back to the set id) and the language list of the family."""
    splits = read_splits(f"{name}_r{r}")
    for sets in splits.values():
        for s in sets:
            s.meta["etymon"] = None
    langs = sorted({l for sets in splits.values() for s in sets for l in s.daughters})
    if not LISTREC_LANGS[name]:
        LISTREC_LANGS[name].extend(langs)
    return splits, langs


def gold_word_id(s, l) -> str:
    return f"{group_of(s)}:{l}:{''.join(s.daughters[l])}"


def concept_pair_probs(det, words, concept_of) -> dict[tuple[int, int], float]:
    """The first-stage probabilities of every cross-language pair of one concept slot (the concept is the
    block; no surface or reconstruction blocking)."""
    by_concept = defaultdict(list)
    for i, w in enumerate(words):
        by_concept[concept_of[w.id]].append(i)
    pairs = [(x, y) for ids in by_concept.values() for p, x in enumerate(ids) for y in ids[p + 1:] if words[x].lang != words[y].lang]
    if not pairs:
        return {}
    X = np.array([det.features(words[i], words[j]) for i, j in pairs])
    return {c: float(v) for c, v in zip(pairs, det.clf.predict_proba(X)[:, 1])}


def topk_pairs(words, probs: dict, k: int) -> dict:
    """The pairs that are among the k most probable partners of one of their words in the other's language."""
    if not k:
        return dict(probs)
    best = defaultdict(list)
    for (i, j), p in probs.items():
        best[(i, words[j].lang)].append((p, j))
        best[(j, words[i].lang)].append((p, i))
    keep = set()
    for (i, _), lst in best.items():
        for p, j in sorted(lst, reverse=True)[:k]:
            keep.add((min(i, j), max(i, j)))
    return {(i, j): p for (i, j), p in probs.items() if (min(i, j), max(i, j)) in keep}


# ----------------------------------------------------------------------------- pooled tuning
def bcubed_masked(words, clusters, keep) -> dict:
    """B-cubed precision / recall averaged over the kept words only (the clustering is over all words);
    exact sets over the gold sets whose words are all kept."""
    cl_of = {i: k for k, c in enumerate(clusters) for i in c}
    gold_of = defaultdict(set)
    for i, w in enumerate(words):
        gold_of[w.set_id].add(i)
    P = R = 0.0
    n = 0
    for i, w in enumerate(words):
        if not keep[i]:
            continue
        c = set(clusters[cl_of[i]])
        g = gold_of[w.set_id]
        inter = len(c & g)
        P += inter / len(c)
        R += inter / len(g)
        n += 1
    if not n:
        return {"p": 0.0, "r": 0.0, "f": 0.0, "n": 0, "exact": 0, "n_gold": 0}
    P, R = P / n, R / n
    kept_gold = [g for g in gold_of.values() if all(keep[i] for i in g)]
    cl_sets = {frozenset(c) for c in clusters}
    return {"p": 100 * P, "r": 100 * R, "f": 200 * P * R / (P + R) if P + R else 0.0, "n": n,
            "exact": sum(frozenset(g) in cl_sets for g in kept_gold), "n_gold": len(kept_gold)}


def pair_counts(words, pdict, t, keep) -> tuple[int, int, int]:
    """(true positives, predicted pairs, gold pairs) over the pairs of kept words."""
    by = defaultdict(list)
    for i, w in enumerate(words):
        by[w.set_id].append(i)
    gold = set()
    for ids in by.values():
        for p in range(len(ids)):
            for q in range(p + 1, len(ids)):
                a, b = ids[p], ids[q]
                if keep[a] and keep[b]:
                    gold.add((min(a, b), max(a, b)))
    pred = {(min(i, j), max(i, j)) for (i, j), p in pdict.items() if p >= t and keep[i] and keep[j]}
    return len(gold & pred), len(pred), len(gold)


def tune_pooled(det, lists, grid=GRID8):
    """lists: [(words, pair probabilities, keep mask)].  The clustering threshold with the best B-cubed F
    over the kept words of all lists (word-weighted; each list is clustered on its own), and the pair
    threshold with the best pooled pairwise F1."""
    best = None
    for t in grid:
        P = R = 0.0
        n = ex = ng = 0
        for words, pdict, keep in lists:
            b = bcubed_masked(words, det.cluster(words, pdict, t, 1), keep)
            P += b["p"] * b["n"]
            R += b["r"] * b["n"]
            n += b["n"]
            ex += b["exact"]
            ng += b["n_gold"]
        P, R = P / max(1, n), R / max(1, n)
        f = 2 * P * R / (P + R) if P + R else 0.0
        if best is None or f > best[1]["f"]:
            best = (t, {"p": P, "r": R, "f": f, "exact_sets": 100 * ex / max(1, ng), "n_words": n})
    bp = None
    for t in grid:
        tp = pr = g = 0
        for words, pdict, keep in lists:
            x, y, z = pair_counts(words, pdict, t, keep)
            tp, pr, g = tp + x, pr + y, g + z
        prec, rec = (tp / pr if pr else 0.0), (tp / g if g else 0.0)
        f1 = 200 * prec * rec / (prec + rec) if prec + rec else 0.0
        if bp is None or f1 > bp[1]["f1"]:
            bp = (t, {"precision": 100 * prec, "recall": 100 * rec, "f1": f1, "n_gold_pairs": g})
    return best[0], best[1], bp[0], bp[1]


def fit8(X, y, seed=0):
    """The round-6 second stage; a constant when the training rows hold one class only."""
    if len(y) == 0 or y.min() == y.max():
        return ("const", float(y[0]) if len(y) else 0.0)
    return rc.fit(X, y, None, seed)


def predict8(model, X):
    if model[0] == "const":
        return np.full(len(X), model[1])
    return rc.predict(model, X)


def exact_kept(sets, groups_of_kept: dict[str, frozenset]) -> float:
    """The share of the gold sets with a proto-form that come out exactly (the distractor groups do not count)."""
    have = {frozenset(s.meta["members"]) for s in sets}
    return 100 * sum(m in have for m in groups_of_kept.values()) / max(1, len(groups_of_kept))


# ----------------------------------------------------------------------------- one re-split
class Resplit:
    """Everything of one random re-split: the splits, the family's CRF ensemble and reconstructor, the
    first-stage detector, and the state of the dev and test word lists through the iterations."""

    def __init__(self, name: str, r: int, a):
        self.name, self.r = name, r
        self.dataset = f"{name}_r{r}"
        self.proto = LISTREC[name][1]
        self.splits, self.langs = load_family_splits(name, r)
        self.kept = {s.id for sets in self.splits.values() for s in sets}
        self.rows = parse_rows(name)
        res = ic.RES / self.dataset
        with open(res / "classic" / "crf.pkl", "rb") as f:
            self.crf = pickle.load(f)
        self.lam = json.loads((res / "ens2" / "rerank_crf_tta.json").read_text(encoding="utf-8"))["best_lambda"]
        out = RES8 / self.dataset
        out.mkdir(parents=True, exist_ok=True)
        self.dec = Decoder(self.crf, set(), [f"results/{self.dataset}/gru_s0", f"results/{self.dataset}/transformer_s0"],
                           cache_file=None if a.limit else out / "decode_cache.jsonl", lam=self.lam, mu=0.0)
        self.state: dict[str, dict] = {}
        self.stage1: dict = {}
        self.models: list[dict] = []

    def sets_of(self, sp: str, a):
        return self.splits[sp][:a.limit] if a.limit else self.splits[sp]

    def word_list(self, det, sets, distractors: bool):
        """The words of the held-out sets and, in their concept slots, the distractors of the source word
        list (words of cognate sets without a proto-form or with fewer than two reflexes)."""
        kept = det.words_of(sets)
        concept_of = {w.id: self.rows[(w.set_id, w.lang)][0] for w in kept}
        if distractors:
            concepts = set(concept_of.values())
            for (sid, doc), (concept, toks) in self.rows.items():
                if doc != self.proto and doc in self.langs and sid not in self.kept and concept in concepts:
                    w = Word(f"{sid}:{doc}:{''.join(toks)}", sid, doc, list(toks), det.reconstruct_alone(doc, toks))
                    kept.append(w)
                    concept_of[w.id] = concept
        kept.sort(key=lambda w: w.id)
        return kept, concept_of

    def first_stage(self, a):
        """The round-4 detectors trained on the training split; the dev and test word lists (with the
        distractors) blocked on surface / reconstruction similarity or on the concept; thresholds and the
        feature set chosen on dev; that detector's assembly is kept."""
        t0 = time.time()
        self.stage1, cand = {}, {}
        for fs in a.stage1.split(","):
            det = CognateDetector(self.langs, crf=self.crf, feature_set=fs).fit(self.splits["train"], n_anchor=a.anchors, verbose=False)
            rep = {"seconds_fit": time.time() - t0}
            thr = tpair = None
            for sp in ("dev", "test"):
                sets = self.sets_of(sp, a)
                words, concept_of = self.word_list(det, sets, not a.no_distractors)
                probs = concept_pair_probs(det, words, concept_of) if a.concepts else det.pair_probs(words)
                if sp == "dev":
                    thr, _, tpair, _ = tune_pooled(det, [(words, probs, [True] * len(words))])
                clusters = det.cluster(words, probs, thr, 1)
                groups_kept = {group_of(s): frozenset(gold_word_id(s, l) for l in s.daughters if l in self.langs and s.daughters[l]) for s in sets}
                rep[sp] = {"n_words": len(words), "n_kept_words": sum(w.set_id in self.kept for w in words), "n_gold_sets": len(sets),
                           "n_candidates": len(probs), "threshold": thr, "threshold_pairwise": tpair,
                           "pairwise": pairwise_eval(words, probs, tpair), **bcubed(words, clusters),
                           "exact_kept": 100 * sum(frozenset(words[i].id for i in c) in set(groups_kept.values()) for c in clusters) / max(1, len(groups_kept))}
                cand[(fs, sp)] = (det, words, concept_of, probs, clusters, groups_kept)
            rep["seconds"] = time.time() - t0
            t0 = time.time()
            self.stage1[fs] = rep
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

    def choose_stage1(self, a) -> str:
        """The first-stage feature set with the best dev B-cubed F (ties to the full set); round 12 overrides it."""
        return max(a.stage1.split(","), key=lambda fs: (round(self.stage1[fs]["dev"]["f"], 6), fs == "all"))

    def record(self, st, it, sets, recons, thr, tpair, n_pairs, changed, pdict, cr=None) -> dict:
        h = dict(iteration=it, threshold=thr, threshold_pairwise=tpair, n_pairs=n_pairs, changed_sets=changed,
                 pairwise=pairwise_eval(st["words"], pdict, tpair), **st["gold"].evaluate(sets, recons))
        h["exact_kept"] = exact_kept(sets, st["groups_kept"])
        h["n_distractors_in_impure"] = sum(1 for s in sets if not s.meta["pure"] for w in s.meta["members"] if wid_parts(w)[0] not in self.kept)
        if cr is not None:
            h["candidates"] = cr
        return h

    def start(self, a):
        """Iteration 0: the first-stage assembly reconstructed; the gold sets through the same reconstructor."""
        for sp in ("dev", "test"):
            st = self.state[sp]
            st["recons"] = self.dec.decode(st["sets"])
            st["hist"] = [self.record(st, 0, st["sets"], st["recons"], st["threshold"], st["threshold_pairwise"], len(st["probs"]), 0, st["probs"])]
            st["sets_at"] = {0: (st["sets"], st["recons"])}
            st["ok_at"][0] = self.word_ok(st["sets"], st["recons"], st["gold"])
            gold_sets = [make_set(s.id, sorted(m), st["tokens_of"], st["targets"]) for s, m in zip(self.sets_of(sp, a), st["groups_kept"].values())]
            st["gold_eval"] = st["gold"].evaluate(gold_sets, self.dec.decode(gold_sets))
            del st["probs"]

    @staticmethod
    def word_ok(sets, recons, gold) -> dict[str, bool]:
        return {w: r["pred"] == gold.target[w] for s, r in zip(sets, recons) for w in s.meta["members"] if w in gold.target}

    def featurise(self, sp: str, a):
        st = self.state[sp]
        view = SetView(self.crf, st["sets"], st["recons"], self.langs, st["deriv_cache"], 1, st["tokens_of"])
        cands = candidate_pairs(st["words"], st["idx"], st["pairs4"], view, a.agree, 1, False, None)
        if a.concepts:
            co, words = st["concept_of"], st["words"]
            cands = {(i, j): v for (i, j), v in cands.items() if co[words[i].id] == co[words[j].id]}
        keys, X, y = featurise(st["words"], cands, view)
        return keys, X, y, candidate_recall(st["words"], cands)

    def apply(self, sp: str, it: int, keys, pdict, thr, tpair, cr):
        """Re-cluster the word list with the pair probabilities, reconstruct what changed, record."""
        st = self.state[sp]
        words = st["words"]
        clusters = st["det"].cluster(words, pdict, thr, 1)
        new_sets = [make_set(f"r{it}_{k}", [words[i].id for i in c], st["tokens_of"], st["targets"]) for k, c in enumerate(clusters)]
        changed = partition_delta(st["sets"], new_sets)
        recons = self.dec.decode(new_sets)
        st["hist"].append(self.record(st, it, new_sets, recons, thr, tpair, len(keys), changed, pdict, cr))
        st["sets"], st["recons"] = new_sets, recons
        st["sets_at"][it] = (new_sets, recons)
        st["ok_at"][it] = self.word_ok(new_sets, recons, st["gold"])
        return changed


def fmt(h) -> str:
    pw = h["pairwise"]
    return (f"{h['n_sets']} sets ({h['changed_sets']} new), pairs {h['n_pairs']} (cand. R {pw['candidate_recall']:.1f}; F1 {pw['f1']:.1f} "
            f"at {h['threshold_pairwise']}; clustering at {h['threshold']}), B3F {h['bcubed_f']:.1f} (P {h['bcubed_p']:.1f} R {h['bcubed_r']:.1f}), "
            f"exact {h['exact_kept']:.1f}%, mixed {h['mixed_sets_pct']:.1f}%, set acc {h['set_acc']:.1f}, word acc {h['word_acc']:.2f}")


def mean_sd(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return {"mean": None, "sd": None, "n": 0}
    m = sum(xs) / len(xs)
    return {"mean": m, "sd": (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0, "n": len(xs)}


# ----------------------------------------------------------------------------- one family
def run_family(name: str, a) -> dict:
    t_start = time.time()
    R = [Resplit(name, r, a) for r in a.resplits]
    for rs in R:
        t0 = time.time()
        rs.first_stage(a)
        rs.start(a)
        s1 = ", ".join(f"{fs} {rs.stage1[fs]['dev']['f']:.1f} / {rs.stage1[fs]['test']['f']:.1f}" for fs in a.stage1.split(","))
        print(f"[{rs.dataset}] first stage (dev / test B3F): {s1}; chosen {rs.stage1['chosen']}; words {rs.state['test']['hist'][0]['n_words']} "
              f"({rs.stage1['all']['test']['n_kept_words']} of the gold sets); gold-set word acc dev {rs.state['dev']['gold_eval']['word_acc']:.1f} "
              f"test {rs.state['test']['gold_eval']['word_acc']:.1f}; it 0 test: {fmt(rs.state['test']['hist'][0])}  [{time.time() - t0:.0f}s]", flush=True)
    det = CognateDetector(R[0].langs)       # clustering only
    for it in range(1, a.max_iter + 1):
        t0 = time.time()
        feats = {rs.r: rs.featurise("dev", a) for rs in R}
        if a.pool == "same":
            for rs in R:
                keys, X, y, cr = feats[rs.r]
                words = rs.state["dev"]["words"]
                folds = np.array([fold_of(words[i].set_id) for i, j in keys], dtype=int)
                oof = np.zeros(len(y))
                for k in (0, 1):
                    oof[folds == k] = predict8(fit8(X[folds != k], y[folds != k], a.seed), X[folds == k])
                pdict = dict(zip(keys, oof.tolist()))
                thr, b, tpair, pw = tune_pooled(det, [(words, pdict, [True] * len(words))])
                rs.models.append({"model": fit8(X, y, a.seed), "threshold": thr, "threshold_pairwise": tpair, "n_rows": len(keys),
                                  "n_positive": int(y.sum()), "dev_oof": b, "dev_pairwise": pw})
                rs.apply("dev", it, keys, pdict, thr, tpair, cr)
        else:
            Xs, ys, folds = [], [], []
            for rs in R:
                keys, X, y, cr = feats[rs.r]
                Xs.append(X)
                ys.append(y)
                folds.append(np.array([fold_of(rs.state["dev"]["words"][i].set_id) for i, j in keys], dtype=int))
            Xp, yp, fp = np.concatenate(Xs), np.concatenate(ys), np.concatenate(folds)
            oof = np.zeros(len(yp))
            for k in (0, 1):
                oof[fp == k] = predict8(fit8(Xp[fp != k], yp[fp != k], a.seed), Xp[fp == k])
            offs = np.cumsum([0] + [len(x) for x in Xs])
            pdicts = {rs.r: dict(zip(feats[rs.r][0], oof[offs[n]:offs[n + 1]].tolist())) for n, rs in enumerate(R)}
            thr, b, tpair, pw = tune_pooled(det, [(rs.state["dev"]["words"], pdicts[rs.r], [True] * len(rs.state["dev"]["words"])) for rs in R])
            for rs in R:                    # the model and thresholds for this test list: without its groups
                tg = rs.state["test"]["groups"]
                lists = [(o.state["dev"]["words"], pdicts[o.r], [w.set_id not in tg for w in o.state["dev"]["words"]]) for o in R]
                thr_r, b_r, tpair_r, pw_r = tune_pooled(det, lists)
                mask = np.concatenate([np.array([(o.state["dev"]["words"][i].set_id not in tg) and (o.state["dev"]["words"][j].set_id not in tg)
                                                 for i, j in feats[o.r][0]], dtype=bool) for o in R])
                rs.models.append({"model": fit8(Xp[mask], yp[mask], a.seed), "threshold": thr_r, "threshold_pairwise": tpair_r,
                                  "n_rows": int(mask.sum()), "n_positive": int(yp[mask].sum()), "dev_oof": b_r, "dev_pairwise": pw_r,
                                  "pool_threshold": thr, "pool_oof": b})
            for rs in R:
                rs.apply("dev", it, feats[rs.r][0], pdicts[rs.r], thr, tpair, feats[rs.r][3])
        for rs in R:
            keys, X, y, cr = rs.featurise("test", a)
            m = rs.models[-1]
            pdict = dict(zip(keys, predict8(m["model"], X).tolist()))
            rs.apply("test", it, keys, pdict, m["threshold"], m["threshold_pairwise"], cr)
            print(f"[{rs.dataset}] it {it} dev: {fmt(rs.state['dev']['hist'][-1])}", flush=True)
            print(f"[{rs.dataset}] it {it} test: {fmt(rs.state['test']['hist'][-1])}", flush=True)
        print(f"== {name} it {it} done in {time.time() - t0:.0f}s", flush=True)
        if all(rs.state[sp]["hist"][-1]["changed_sets"] == 0 for rs in R for sp in ("dev", "test")):
            break
    # the number of iterations: by the dev word accuracy (earliest best), over the kept dev words
    out = {"family": name, "pool": a.pool, "concepts": a.concepts, "distractors": not a.no_distractors, "topk": a.topk, "agree": a.agree,
           "max_iter": a.max_iter, "stage1_sets": a.stage1, "resplits": {}}
    for rs in R:
        tg = rs.state["test"]["groups"] if a.pool == "all" else set()
        pool = R if a.pool == "all" else [rs]
        n_it = len(rs.state["test"]["hist"])
        dev_acc = []
        for it in range(n_it):
            ok = [c for o in pool for w, c in o.state["dev"]["ok_at"][min(it, len(o.state["dev"]["ok_at"]) - 1)].items() if wid_parts(w)[0] not in tg]
            dev_acc.append(100 * sum(ok) / max(1, len(ok)))
        best = max(range(n_it), key=lambda k: (round(dev_acc[k], 6), -k))
        sets, recons = rs.state["test"]["sets_at"][best]
        if not a.limit:
            rc.write_sets(RES8 / rs.dataset / f"sets_test_{a.tag}.jsonl", sets, recons)
        out["resplits"][rs.r] = {"dataset": rs.dataset, "langs": rs.langs, "lambda": rs.lam, "stage1": rs.stage1,
                                 "dev": rs.state["dev"]["hist"], "test": rs.state["test"]["hist"], "dev_word_acc_for_selection": dev_acc,
                                 "best_iter": best, "test_final": rs.state["test"]["hist"][best],
                                 "gold": {sp: rs.state[sp]["gold_eval"] for sp in ("dev", "test")},
                                 "models": [{k: v for k, v in m.items() if k != "model"} for m in rs.models], "decoded_sets": rs.dec.decoded}
        print(f"[{rs.dataset}] best iteration {best} (dev word acc {[round(x, 2) for x in dev_acc]}); test final: {fmt(rs.state['test']['hist'][best])}; "
              f"gold sets {rs.state['test']['gold_eval']['word_acc']:.2f}", flush=True)
    rows = list(out["resplits"].values())
    agg = {}
    for key in ("bcubed_f", "bcubed_p", "bcubed_r", "exact_sets", "exact_kept", "mixed_sets_pct", "set_acc", "word_acc", "n_sets", "n_words"):
        agg[f"it0_{key}"] = mean_sd([x["test"][0][key] for x in rows])
        agg[f"final_{key}"] = mean_sd([x["test_final"][key] for x in rows])
    for key in ("f1", "precision", "recall", "candidate_recall"):
        agg[f"it0_pair_{key}"] = mean_sd([x["test"][0]["pairwise"][key] for x in rows])
        agg[f"final_pair_{key}"] = mean_sd([x["test_final"]["pairwise"][key] for x in rows])
    agg["gold_word_acc"] = mean_sd([x["gold"]["test"]["word_acc"] for x in rows])
    agg["gold_set_acc"] = mean_sd([x["gold"]["test"]["set_acc"] for x in rows])
    agg["best_iter"] = mean_sd([x["best_iter"] for x in rows])
    agg["n_kept_words"] = mean_sd([x["stage1"]["all"]["test"]["n_kept_words"] for x in rows])
    agg["n_gold_sets"] = mean_sd([x["stage1"]["all"]["test"]["n_gold_sets"] for x in rows])
    agg["chosen"] = {fs: sum(x["stage1"]["chosen"] == fs for x in rows) for fs in a.stage1.split(",")}
    agg["stage1"] = {fs: {k: mean_sd([x["stage1"][fs]["test"][k] for x in rows]) for k in ("f", "p", "r", "exact_kept")}
                     | {"pair_f1": mean_sd([x["stage1"][fs]["test"]["pairwise"]["f1"] for x in rows]),
                        "candidate_recall": mean_sd([x["stage1"][fs]["test"]["pairwise"]["candidate_recall"] for x in rows]),
                        "dev_f": mean_sd([x["stage1"][fs]["dev"]["f"] for x in rows])}
                     for fs in a.stage1.split(",")}
    out["mean"] = agg
    out["seconds"] = time.time() - t_start
    print(f"== {name} [{a.tag}]: test B3F {agg['it0_bcubed_f']['mean']:.1f} -> {agg['final_bcubed_f']['mean']:.1f}, exact "
          f"{agg['it0_exact_kept']['mean']:.1f} -> {agg['final_exact_kept']['mean']:.1f}, pair F1 {agg['it0_pair_f1']['mean']:.1f} -> "
          f"{agg['final_pair_f1']['mean']:.1f}, word acc {agg['it0_word_acc']['mean']:.2f} -> {agg['final_word_acc']['mean']:.2f} "
          f"(gold sets {agg['gold_word_acc']['mean']:.2f}); {out['seconds']:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="purus", help="one of " + ",".join(LISTREC) + ", or a comma-separated list")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    ap.add_argument("--concepts", action="store_true", help="block the detection on the concept of the source row")
    ap.add_argument("--no_distractors", action="store_true", help="word lists of the held-out sets only (no distractors)")
    ap.add_argument("--pool", default="all", choices=["same", "all"], help="second-stage training data: the dev list of the same re-split, or of all")
    ap.add_argument("--stage1", default="all,nocrf,surface", help="first-stage feature sets (chosen on dev)")
    ap.add_argument("--topk", type=int, default=5, help="second-stage candidates: the k best first-stage partners of a word per language (0 = all)")
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--agree", type=float, default=0.2)
    ap.add_argument("--max_iter", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sets of dev and test")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.resplits = [int(x) for x in a.resplits.split(",")]
    assert "all" in a.stage1.split(",")
    if a.tag is None:
        a.tag = ("con" if a.concepts else "noc") + "_" + a.pool + ("_nodis" if a.no_distractors else "") + ("_limit" if a.limit else "")
    for name in a.family.split(","):
        out = run_family(name, a)
        d = RES8 / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
