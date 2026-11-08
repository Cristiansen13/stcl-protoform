"""Tests for round 8: the second stage on the List et al. families (scripts/families_cognates.py).
python -m pytest tests/test_round8.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
from protorec.cognates import CognateDetector, Word  # noqa: E402
from protorec.data import read_splits  # noqa: E402

LANGS = ["A", "B", "C"]


def toy_words():
    # two gold groups (g1: A/B/C, g2: A/B) and one distractor group (d: C)
    ids = [("g1", "A", "pa"), ("g1", "B", "pa"), ("g1", "C", "ba"), ("g2", "A", "ku"), ("g2", "B", "ko"), ("d", "C", "ki")]
    return [Word(f"{g}:{l}:{f}", g, l, list(f), []) for g, l, f in ids]


def test_topk_keeps_the_best_partner_per_language():
    words = toy_words()
    probs = {(0, 1): 0.9, (0, 2): 0.8, (0, 4): 0.1, (3, 4): 0.7, (3, 2): 0.2, (3, 5): 0.3, (4, 5): 0.05, (1, 2): 0.6}
    kept = fc.topk_pairs(words, probs, 1)
    assert (0, 1) in kept and (0, 2) in kept and (3, 4) in kept
    assert (0, 4) not in kept                      # A:ku is B:ko's best A partner, A:pa's best B partner is B:pa
    assert (3, 5) in kept                          # C:ki's best A partner
    assert fc.topk_pairs(words, probs, 0) == probs


def test_masked_bcubed_and_exact_kept():
    words = toy_words()
    clusters = [[0, 1, 2], [3, 4, 5]]              # g1 exact, g2 merged with the distractor
    full = fc.bcubed_masked(words, clusters, [True] * 6)
    assert full["p"] < 100 and full["r"] == 100 and full["exact"] == 1 and full["n_gold"] == 3
    only_g1 = fc.bcubed_masked(words, clusters, [True, True, True, False, False, False])
    assert only_g1["p"] == 100 and only_g1["f"] == 100 and only_g1["n"] == 3 and only_g1["n_gold"] == 1
    sets = [type("S", (), {"meta": {"members": [words[i].id for i in c]}})() for c in clusters]
    groups = {"g1": frozenset(w.id for w in words[:3]), "g2": frozenset(w.id for w in words[3:5])}
    assert fc.exact_kept(sets, groups) == 50.0


def test_pooled_tuning_picks_a_threshold_that_separates():
    words = toy_words()
    det = CognateDetector(LANGS)
    probs = {(0, 1): 0.9, (0, 2): 0.8, (1, 2): 0.7, (3, 4): 0.6, (3, 5): 0.4, (4, 5): 0.35, (0, 4): 0.1}
    thr, b, tpair, pw = fc.tune_pooled(det, [(words, probs, [True] * 6)])
    assert 0.35 < thr <= 0.6 and b["f"] == 100 and b["exact_sets"] == 100
    assert 0.35 < tpair <= 0.6 and pw["f1"] == 100
    thr2, b2, _, _ = fc.tune_pooled(det, [(words, probs, [True] * 6), (words, probs, [False] * 5 + [True])])
    assert b2["n_words"] == 7 and thr2 == thr


def test_constant_second_stage_when_one_class():
    X = np.zeros((4, len(fc.rc.FEATS)))
    m = fc.fit8(X, np.ones(4, dtype=int))
    assert m[0] == "const" and list(fc.predict8(m, X)) == [1.0] * 4
    assert fc.fit8(X[:0], np.zeros(0, dtype=int))[0] == "const"


def test_source_rows_match_the_loader_and_hold_distractors():
    rows = fc.parse_rows("purus")
    sp = read_splits("purus_r0")
    kept = {s.id for v in sp.values() for s in v}
    for s in sp["test"]:
        for l, d in s.daughters.items():
            concept, toks = rows[(s.id, l)]
            assert toks == d and concept == s.meta["concept"]
    distractors = [k for k, (c, t) in rows.items() if k[0] not in kept and k[1] != "ProtoPurus"]
    assert len(distractors) > 100 and all(t for k, (c, t) in rows.items())
