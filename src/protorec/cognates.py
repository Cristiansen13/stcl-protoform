"""Cognate detection and cognate-set assembly: the step of the comparative method that precedes
reconstruction.

Everything else in the project starts from gold cognate sets.  Here two words of different languages
are classified as cognate or not from

* surface similarity (normalised edit distance, length difference, first / last token, bigram Dice),
* sound-correspondence similarity: a Needleman-Wunsch alignment under pointwise-mutual-information
  scores of token pairs estimated from the aligned reflex pairs of the training cognate sets (one
  re-alignment pass, as in LexStat),
* reconstruction agreement: the per-language CRF reconstructs a proto-form from each word alone; two
  words whose independent reconstructions coincide are probably cognate even when their surface forms
  are not similar (nuit / noapte -> noctem).

A gradient-boosting classifier combines the features; cognate sets are then assembled by constrained
average-linkage clustering (at most one word per language in a set), and the assembled sets can be
fed to the reconstruction pipeline for an end-to-end evaluation.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import editdistance
import numpy as np

from .align import GAP, nw_align
from .data import CognateSet


def ned(a, b) -> float:
    if not a and not b:
        return 0.0
    return editdistance.eval(a, b) / max(len(a), len(b))


def dice(a, b) -> float:
    ba = Counter(zip(a, a[1:])) if len(a) > 1 else Counter([(a[0], "")] if a else [])
    bb = Counter(zip(b, b[1:])) if len(b) > 1 else Counter([(b[0], "")] if b else [])
    inter = sum((ba & bb).values())
    tot = sum(ba.values()) + sum(bb.values())
    return 2 * inter / tot if tot else 0.0


@dataclass
class Word:
    id: str          # "<group>:<lang>:<form>"
    set_id: str      # gold group: the etymon (ProtoRom stores several cognate sets per etymon), else the set id
    lang: str
    tokens: list
    recon: list      # CRF reconstruction from this word alone ([] if no CRF)


def group_of(s: CognateSet) -> str:
    return str(s.meta.get("etymon") or s.id)


class PMIScorer:
    """PMI sound-correspondence similarity per language pair."""

    def __init__(self, iters: int = 2, floor: float = -2.0):
        self.iters, self.floor = iters, floor
        self.pmi: dict[tuple[str, str], dict] = {}

    def fit(self, sets: list[CognateSet], langs: list[str]) -> "PMIScorer":
        pairs = defaultdict(list)
        for s in sets:
            ls = [l for l in langs if l in s.daughters and s.daughters[l]]
            for i in range(len(ls)):
                for j in range(i + 1, len(ls)):
                    pairs[(ls[i], ls[j])].append((s.daughters[ls[i]], s.daughters[ls[j]]))
        for key, ps in pairs.items():
            sim = None
            pmi: dict = {}
            for _ in range(self.iters):
                cnt, ca, cb, n = Counter(), Counter(), Counter(), 0
                for a, b in ps:
                    aa, bb, _ = nw_align(a, b, sim)
                    for x, y in zip(aa, bb):
                        if GAP in (x, y):
                            continue
                        cnt[(x, y)] += 1
                        ca[x] += 1
                        cb[y] += 1
                        n += 1
                pmi = {(x, y): math.log((c / n) / ((ca[x] / n) * (cb[y] / n))) for (x, y), c in cnt.items()}
                sim = self._simfn(pmi)
            self.pmi[key] = pmi
        return self

    def _simfn(self, pmi):
        floor = self.floor

        def sim(x, y):
            return pmi.get((x, y), floor)
        return sim

    def score(self, la: str, a, lb: str, b) -> tuple[float, float]:
        """(mean PMI per alignment column, fraction of columns with positive PMI)."""
        if (la, lb) in self.pmi:
            pmi = self.pmi[(la, lb)]
        elif (lb, la) in self.pmi:
            pmi = self.pmi[(lb, la)]
            a, b = b, a
        else:
            return 0.0, 0.0
        aa, bb, _ = nw_align(a, b, self._simfn(pmi))
        vals = [pmi.get((x, y), self.floor) if GAP not in (x, y) else -1.0 for x, y in zip(aa, bb)]
        if not vals:
            return 0.0, 0.0
        return sum(vals) / len(vals), sum(v > 0 for v in vals) / len(vals)


FEATURES = ["ned", "len_diff", "first_eq", "last_eq", "dice", "pmi_mean", "pmi_pos", "recon_ned", "recon_eq", "pair"]


class CognateDetector:
    def __init__(self, langs: list[str], crf=None, feature_set: str = "all", seed: int = 0,
                 max_ned: float = 0.6, max_recon_ned: float = 0.5):
        self.langs = list(langs)
        self.crf = crf
        self.feature_set = feature_set      # "all", "surface" (no PMI, no CRF), "nocrf"
        self.seed = seed
        self.max_ned, self.max_recon_ned = max_ned, max_recon_ned
        self.pmi = PMIScorer()
        self.pairs = {}
        k = 0
        for i, la in enumerate(self.langs):
            for lb in self.langs[i + 1:]:
                self.pairs[(la, lb)] = self.pairs[(lb, la)] = k
                k += 1
        self.clf = None
        self.threshold = 0.5
        self.max_per_lang = 1

    # ------------------------------------------------------------ words
    def reconstruct_alone(self, lang: str, toks: list) -> list:
        if self.crf is None or lang not in self.crf.models or self.feature_set == "surface" or self.feature_set == "nocrf":
            return []
        return self.crf.predict_lang(CognateSet(id="w", target=[], daughters={lang: list(toks)}), lang)[0]

    def words_of(self, sets: list[CognateSet]) -> list[Word]:
        """Distinct (group, language, form) words; the same form in two sets of one etymon is one word."""
        out, seen = [], set()
        for s in sets:
            g = group_of(s)
            for l, d in s.daughters.items():
                key = (g, l, "".join(d))
                if l in self.langs and d and key not in seen:
                    seen.add(key)
                    out.append(Word(f"{g}:{l}:{''.join(d)}", g, l, list(d), self.reconstruct_alone(l, d)))
        return out

    # --------------------------------------------------------- features
    def features(self, a: Word, b: Word) -> list[float]:
        f = [ned(a.tokens, b.tokens), abs(len(a.tokens) - len(b.tokens)) / max(len(a.tokens), len(b.tokens), 1),
             float(a.tokens[0] == b.tokens[0]), float(a.tokens[-1] == b.tokens[-1]), dice(a.tokens, b.tokens)]
        if self.feature_set == "surface":
            f += [0.0, 0.0]
        else:
            f += list(self.pmi.score(a.lang, a.tokens, b.lang, b.tokens))
        if a.recon and b.recon:
            f += [ned(a.recon, b.recon), float(a.recon == b.recon)]
        else:
            f += [1.0, 0.0]
        f.append(float(self.pairs.get((a.lang, b.lang), -1)))
        return f

    def candidates(self, words: list[Word]) -> list[tuple[int, int]]:
        """Blocking: cross-language pairs whose forms, or whose independent reconstructions, are close."""
        by_lang = defaultdict(list)
        for i, w in enumerate(words):
            by_lang[w.lang].append(i)
        out = []
        langs = [l for l in self.langs if l in by_lang]
        for i, la in enumerate(langs):
            for lb in langs[i + 1:]:
                for x in by_lang[la]:
                    wx = words[x]
                    tx, rx = wx.tokens, wx.recon
                    for y in by_lang[lb]:
                        wy = words[y]
                        if ned(tx, wy.tokens) <= self.max_ned or (rx and wy.recon and ned(rx, wy.recon) <= self.max_recon_ned):
                            out.append((x, y))
        return out

    # ---------------------------------------------------------------- fit
    def fit(self, train: list[CognateSet], n_anchor: int = 6000, hard: int = 8, easy: int = 4, verbose=True):
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = random.Random(self.seed)
        if self.feature_set != "surface":
            self.pmi.fit(train, self.langs)
        words = self.words_of(train)
        by_set = defaultdict(list)
        for i, w in enumerate(words):
            by_set[w.set_id].append(i)
        X, y = [], []
        for ids in by_set.values():   # positives: every cross-language pair of a set
            for p in range(len(ids)):
                for q in range(p + 1, len(ids)):
                    X.append(self.features(words[ids[p]], words[ids[q]]))
                    y.append(1)
        n_pos = len(y)
        # negatives: hard (closest by form or by reconstruction, other sets, other languages) and random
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
            cands.sort(key=lambda j: min(ned(w.tokens, words[j].tokens),
                                         ned(w.recon, words[j].recon) if w.recon and words[j].recon else 1.0))
            chosen = cands[:hard]
            for _ in range(easy):
                j = rng.randrange(len(words))
                if words[j].lang != w.lang and words[j].set_id != w.set_id:
                    chosen.append(j)
            for j in chosen:
                X.append(self.features(w, words[j]))
                y.append(0)
        X, y = np.array(X), np.array(y)
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=self.seed,
                                                  categorical_features=[len(FEATURES) - 1]).fit(X, y)
        if verbose:
            print(f"cognate detector [{self.feature_set}]: {n_pos} positive and {len(y) - n_pos} negative pairs, "
                  f"{len(words)} words", flush=True)
        return self

    # ------------------------------------------------------------ predict
    def pair_probs(self, words: list[Word]) -> dict[tuple[int, int], float]:
        cands = self.candidates(words)
        if not cands:
            return {}
        X = np.array([self.features(words[i], words[j]) for i, j in cands])
        p = self.clf.predict_proba(X)[:, 1]
        return {c: float(v) for c, v in zip(cands, p)}

    def cluster(self, words: list[Word], probs: dict, threshold: float, max_per_lang: int | None = None,
                doublet_threshold: float | None = None) -> list[list[int]]:
        """Constrained average-linkage: merge the best pair first, at most max_per_lang words of one
        language in a set (1 = strict cognate sets; 2 admits doublets such as PT ala / asa), only when the
        mean probability over all cross-language pairs of the two clusters is >= threshold (missing pairs
        count 0).  With a doublet_threshold (round 7), two words of one language may share a set only if
        the probability of that same-language pair is >= doublet_threshold (a missing pair counts 0)."""
        mpl = max_per_lang or self.max_per_lang
        parent = list(range(len(words)))
        members = {i: [i] for i in range(len(words))}
        langs = {i: Counter([words[i].lang]) for i in range(len(words))}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for (i, j), p in sorted(probs.items(), key=lambda kv: -kv[1]):
            if p < threshold:
                break
            ci, cj = find(i), find(j)
            if ci == cj or any(langs[ci][l] + n > mpl for l, n in langs[cj].items()):
                continue
            if doublet_threshold is not None and any(
                    probs.get((x, y), probs.get((y, x), 0.0)) < doublet_threshold
                    for x in members[ci] for y in members[cj] if words[x].lang == words[y].lang):
                continue
            tot = 0.0
            for x in members[ci]:
                for y in members[cj]:
                    if words[x].lang != words[y].lang:
                        tot += probs.get((x, y), probs.get((y, x), 0.0))
            n_cross = sum(1 for x in members[ci] for y in members[cj] if words[x].lang != words[y].lang)
            if n_cross == 0 or tot / n_cross < threshold:
                continue
            parent[cj] = ci
            members[ci] += members.pop(cj)
            langs[ci] += langs.pop(cj)
        return [sorted(m) for m in members.values()]

    def tune(self, words: list[Word], probs: dict, grid=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), per_lang=(1, 2)) -> dict:
        best = None
        for mpl in per_lang:
            for t in grid:
                cl = self.cluster(words, probs, t, mpl)
                b = bcubed(words, cl)
                if best is None or b["f"] > best["f"]:
                    best = {"threshold": t, "max_per_lang": mpl, **b}
        self.threshold, self.max_per_lang = best["threshold"], best["max_per_lang"]
        return best


# ------------------------------------------------------------------ evaluation
def pairwise_eval(words: list[Word], probs: dict, threshold: float) -> dict:
    """Precision / recall / F1 over all cross-language pairs (pairs outside the candidate set count as
    negatives); positives are pairs of the same gold set."""
    by_set = defaultdict(list)
    for i, w in enumerate(words):
        by_set[w.set_id].append(i)
    gold = set()
    for ids in by_set.values():
        for p in range(len(ids)):
            for q in range(p + 1, len(ids)):
                a, b = ids[p], ids[q]
                gold.add((a, b) if a < b else (b, a))
    pred = {(i, j) if i < j else (j, i) for (i, j), p in probs.items() if p >= threshold}
    tp = len(gold & pred)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold) if gold else 0.0
    cand = {(i, j) if i < j else (j, i) for (i, j) in probs}
    return {"n_gold_pairs": len(gold), "n_pred_pairs": len(pred), "precision": 100 * prec, "recall": 100 * rec,
            "f1": 200 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "candidate_recall": 100 * len(gold & cand) / len(gold) if gold else 0.0, "n_candidates": len(cand)}


def bcubed(words: list[Word], clusters: list[list[int]]) -> dict:
    """B-cubed precision / recall / F of a clustering against the gold sets (word level)."""
    cl_of = {}
    for k, c in enumerate(clusters):
        for i in c:
            cl_of[i] = k
    gold_of = defaultdict(set)
    for i, w in enumerate(words):
        gold_of[w.set_id].add(i)
    P = R = 0.0
    for i, w in enumerate(words):
        c = set(clusters[cl_of[i]])
        g = gold_of[w.set_id]
        inter = len(c & g)
        P += inter / len(c)
        R += inter / len(g)
    n = len(words)
    P, R = P / n, R / n
    exact = sum(set(c) == gold_of[words[c[0]].set_id] for c in clusters)
    return {"p": 100 * P, "r": 100 * R, "f": 200 * P * R / (P + R) if P + R else 0.0, "n_clusters": len(clusters),
            "n_gold_sets": len(gold_of), "exact_sets": 100 * exact / len(gold_of)}
