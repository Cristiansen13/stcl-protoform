"""Evaluation metrics for proto-word reconstruction.

* ACC  – exact-match accuracy (percentage of perfectly reconstructed words)
* PED  – phoneme / character edit distance (Levenshtein on token sequences)
* NED  – PED normalised by the length of the gold reconstruction
* FER  – feature error rate: PanPhon articulatory feature edit distance
         divided by the gold length (phonetic data only)
* BCFS – B-cubed F-score between the aligned prediction and gold
         (List, 2019): structural similarity that rewards consistent
         correspondences even when the exact symbols differ.
* Cov@k – accuracy when the gold form appears in the top-k candidates
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import editdistance

from .align import nw_align, GAP


def ped(pred: Sequence[str], gold: Sequence[str]) -> int:
    return editdistance.eval(list(pred), list(gold))


def ned(pred: Sequence[str], gold: Sequence[str]) -> float:
    return ped(pred, gold) / max(1, len(gold))


# --------------------------------------------------------------------------- #
# PanPhon feature distance (lazy import; phonetic data only)
# --------------------------------------------------------------------------- #
_dist = None


def _panphon():
    global _dist
    if _dist is None:
        import panphon.distance
        _dist = panphon.distance.Distance()
    return _dist


def _strip_tone(tokens: Sequence[str]) -> list[str]:
    from .data import TONE_LETTERS, SUP_DIGITS
    return [t for t in tokens if not (t[0] in TONE_LETTERS or t[0] in SUP_DIGITS)]


@lru_cache(maxsize=200000)
def _fed_cached(pred: str, gold: str) -> float:
    d = _panphon()
    return d.feature_edit_distance(pred, gold)


def fed(pred: Sequence[str], gold: Sequence[str]) -> float:
    """PanPhon feature edit distance (tones excluded, as their phonetic values
    are abstract in Middle Chinese)."""
    p = "".join(_strip_tone(pred))
    g = "".join(_strip_tone(gold))
    return _fed_cached(p, g)


def fer(pred: Sequence[str], gold: Sequence[str]) -> float:
    g = _strip_tone(gold)
    return fed(pred, gold) / max(1, len(g))


# --------------------------------------------------------------------------- #
# B-cubed F-score on the pairwise alignment (List 2019)
# --------------------------------------------------------------------------- #
def bcubed_f(pred: Sequence[str], gold: Sequence[str]) -> float:
    pa, ga, _ = nw_align(list(pred), list(gold))
    n = len(pa)
    if n == 0:
        return 1.0
    # clusters: positions sharing the same symbol in each sequence
    from collections import defaultdict
    cp, cg = defaultdict(set), defaultdict(set)
    for i, (x, y) in enumerate(zip(pa, ga)):
        cp[x].add(i)
        cg[y].add(i)
    prec = rec = 0.0
    for i, (x, y) in enumerate(zip(pa, ga)):
        inter = len(cp[x] & cg[y])
        prec += inter / len(cp[x])
        rec += inter / len(cg[y])
    prec /= n
    rec /= n
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def corpus_bcfs(preds, golds) -> float:
    """Corpus-level B-cubed F-score exactly as computed by lingrex
    (``lingrex.reconstruct.eval_by_bcubes``), the implementation used by
    Chang et al. (2022), Kim et al. (2023) and Lu et al. (2024)."""
    try:
        from lingrex.reconstruct import eval_by_bcubes
    except Exception:  # pragma: no cover - fallback to per-item mean
        return sum(bcubed_f(p, g) for p, g in zip(preds, golds)) / max(1, len(golds))
    pairs = [(list(p), list(g)) for p, g in zip(preds, golds)]
    return float(eval_by_bcubes(pairs))


def corpus_fer(preds, golds) -> float:
    """Corpus-level feature error rate (PanPhon ``feature_error_rate``):
    total feature edit distance divided by the total number of gold phones.
    Tone tokens are removed first (their phonetic value is abstract)."""
    d = _panphon()
    # ASCII g is not an IPA symbol for PanPhon (Kim et al. apply the same mapping)
    hyp = ["".join(_strip_tone(p)).replace("g", "ɡ") for p in preds]
    ref = ["".join(_strip_tone(g)).replace("g", "ɡ") for g in golds]
    return float(d.feature_error_rate(hyp, ref))


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def evaluate(preds: list[Sequence[str]], golds: list[Sequence[str]], phonetic: bool = False,
             candidates: list[list[Sequence[str]]] | None = None) -> dict:
    """Aggregate metrics over a list of predictions.

    candidates: optional n-best lists (one per item) to compute Cov@5 / Cov@10.
    """
    assert len(preds) == len(golds)
    n = len(golds)
    acc = sum(list(p) == list(g) for p, g in zip(preds, golds)) / n
    peds = [ped(p, g) for p, g in zip(preds, golds)]
    neds = [ned(p, g) for p, g in zip(preds, golds)]
    out = {
        "n": n,
        "acc": 100 * acc,
        "ped": sum(peds) / n,
        "ned": sum(neds) / n,
        "bcfs": corpus_bcfs(preds, golds),
    }
    if phonetic:
        out["fer"] = corpus_fer(preds, golds)
    if candidates is not None:
        for k in (5, 10):
            out[f"cov@{k}"] = 100 * sum(any(list(c) == list(g) for c in cands[:k])
                                        for cands, g in zip(candidates, golds)) / n
    return out


def edit_ops(pred: Sequence[str], gold: Sequence[str]) -> list[tuple[str, str, str]]:
    """List of edit operations (op, pred_token, gold_token) from the NW alignment:
    op in {'sub', 'ins', 'del'} from the point of view of the prediction
    (ins = prediction has an extra token, del = prediction misses a gold token)."""
    pa, ga, _ = nw_align(list(pred), list(gold))
    ops = []
    for x, y in zip(pa, ga):
        if x == y:
            continue
        if x == GAP:
            ops.append(("del", x, y))
        elif y == GAP:
            ops.append(("ins", x, y))
        else:
            ops.append(("sub", x, y))
    return ops
