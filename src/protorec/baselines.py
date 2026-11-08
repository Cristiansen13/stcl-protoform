"""Non-neural baselines for proto-word reconstruction.

* copy_daughter   – output the reflex of a chosen daughter language (fallback to
                    the next most conservative one when it is missing)
* msa_majority    – centre-star multiple alignment of the reflexes followed by a
                    column-wise majority vote (the 'majority constituent'
                    baseline of Kim et al., 2023)
* knn             – instance-based reconstruction: output the protoform of the
                    most similar training cognate set (mean normalised edit
                    distance over the shared daughter languages)
"""
from __future__ import annotations

from collections import defaultdict

from .align import center_star_msa, msa_majority
from .data import CognateSet
from .metrics import ned


def copy_daughter(sets: list[CognateSet], order: list[str]) -> list[list[str]]:
    preds = []
    for s in sets:
        for lang in order:
            if lang in s.daughters:
                preds.append(list(s.daughters[lang]))
                break
        else:
            preds.append([])
    return preds


def majority_vote(sets: list[CognateSet]) -> list[list[str]]:
    preds = []
    for s in sets:
        rows = center_star_msa(list(s.daughters.values()))
        preds.append(msa_majority(rows))
    return preds


class KNNReconstructor:
    """Nearest-neighbour reconstruction over the training cognate sets."""

    def __init__(self, train: list[CognateSet], k: int = 1):
        self.train = train
        self.k = k
        # index by first token of any daughter to prune candidates
        self.index: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, s in enumerate(train):
            for lang, toks in s.daughters.items():
                if toks:
                    self.index[(lang, toks[0])].append(i)

    def _candidates(self, s: CognateSet) -> set[int]:
        c: set[int] = set()
        for lang, toks in s.daughters.items():
            if toks:
                c.update(self.index.get((lang, toks[0]), []))
        return c

    def predict_one(self, s: CognateSet, n_best: int = 1) -> list[list[str]]:
        cands = self._candidates(s)
        if not cands:
            cands = set(range(len(self.train)))
        scored = []
        for i in cands:
            t = self.train[i]
            shared = [l for l in s.daughters if l in t.daughters]
            if not shared:
                continue
            d = sum(ned(s.daughters[l], t.daughters[l]) for l in shared) / len(shared)
            # mild penalty for every language not shared, to prefer complete matches
            d += 0.05 * (len(s.daughters) - len(shared))
            scored.append((d, i))
        scored.sort()
        out, seen = [], set()
        for d, i in scored:
            key = "".join(self.train[i].target)
            if key in seen:
                continue
            seen.add(key)
            out.append(list(self.train[i].target))
            if len(out) >= n_best:
                break
        return out or [[]]

    def predict(self, sets: list[CognateSet], n_best: int = 1) -> list[list[list[str]]]:
        return [self.predict_one(s, n_best) for s in sets]
