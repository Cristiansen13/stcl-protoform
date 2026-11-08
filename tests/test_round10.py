"""Tests for round 10: the cross-slot scorer (scripts/cross_slot_scorer.py).
python -m pytest tests/test_round10.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cross_slot_scorer as cs  # noqa: E402
import partial_cognates as pc  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
from protorec.cognates import Word, ned  # noqa: E402


def toy():
    # 'water' (slot w) and 'tear' (slot t = eye + water) in A and B; a look-alike C:pa in slot x of another group
    words = [Word("g:A:pa", "g", "A", ["p", "a"], []), Word("g:A:pa@7.1", "g", "A", ["p", "a"], []),
             Word("g:B:ba", "g", "B", ["b", "a"], []), Word("g:B:ba@8.1", "g", "B", ["b", "a"], []),
             Word("e:A:mi", "e", "A", ["m", "i"], []), Word("e:B:mi@8.0", "e", "B", ["m", "i"], []),
             Word("h:C:pa", "h", "C", ["p", "a"], [])]
    concept = {"g:A:pa": "w", "g:A:pa@7.1": "t", "g:B:ba": "w", "g:B:ba@8.1": "t", "e:A:mi": "t", "e:B:mi@8.0": "t", "h:C:pa": "x"}
    info = {"g:A:pa": ("1", 0, 1), "g:A:pa@7.1": ("7", 1, 2), "g:B:ba": ("2", 0, 1), "g:B:ba@8.1": ("8", 1, 2),
            "e:A:mi": ("7", 0, 2), "e:B:mi@8.0": ("8", 0, 2), "h:C:pa": ("9", 0, 1)}
    return words, concept, info


def test_support_propagation_and_structure_features():
    words, concept, info = toy()
    same = pc.same_language_sims(words, 0.5)
    base = {(0, 2): 0.9, (4, 5): 0.8, (0, 6): 0.7}            # in-slot A:pa ~ B:ba, the 'eye' morphemes, the look-alike
    sc = cs.Scorer(None, words, concept, info, same, base, pdet_fn=lambda a, b: 1.0 - ned(a.tokens, b.tokens))
    keys = [(1, 2), (0, 2), (1, 3), (0, 6), (0, 1)]              # cross-slot, in-slot, in-slot (tear, both extras), look-alike, same-language
    X = sc.features(keys)
    f = dict(zip(cs.R10_FEATS, X[0]))
    assert f["in_slot"] == 0 and f["prop"] == 0.9 and f["link_sim"] == 1.0 and f["support"] == 2 and f["support_both"] == 2
    assert f["n_morph_a"] == 2 and f["n_morph_b"] == 1 and f["pos_a"] == 1.0 and f["multi_both"] == 0
    f3 = dict(zip(cs.R10_FEATS, X[2]))
    assert f3["in_slot"] == 1 and f3["multi_both"] == 1 and f3["sib"] == 1.0   # the 'eye' morphemes are identical
    f4 = dict(zip(cs.R10_FEATS, X[3]))
    assert f4["support"] == 0 and f4["prop"] == 0 and f4["p_det"] == 1.0        # the look-alike: no colexification support
    f5 = dict(zip(cs.R10_FEATS, X[4]))
    assert f5["same_lang"] == 1 and f5["link_sim"] == 1.0 and f5["surf_ned"] == 0


def test_pair_kinds_metric():
    words, concept, _ = toy()
    pdict = {(0, 2): 0.9, (1, 2): 0.8, (0, 6): 0.9, (0, 1): 0.95, (4, 5): 0.3}
    k = cs.pair_kinds(words, concept, pdict, 0.5)
    assert k["in_slot"]["n_gold"] == 3 and k["in_slot"]["n_pred"] == 1 and k["in_slot"]["precision"] == 100
    assert k["cross_slot"]["n_gold"] == 2 and k["cross_slot"]["recall"] == 50 and k["cross_slot"]["precision"] == 50
    assert k["same_language"]["n_gold"] == 2 and k["same_language"]["f1"] > 0


def test_fit10_uses_the_selected_columns():
    rng = np.random.default_rng(0)
    X = rng.random((60, len(cs.ALL_FEATS)))
    X[:, cs.ALL_FEATS.index("pair")] = rng.integers(0, 5, 60)       # the categorical column holds ids
    y = (X[:, cs.ALL_FEATS.index("support")] > 0.5).astype(int)
    cs.CFG10["cols"] = cs.select_cols("support")
    assert len(cs.CFG10["cols"]) == len(rc.FEATS) + 2
    m = cs.fit10(X, y)
    p = cs.predict10(m, X)
    assert len(p) == 60 and ((p > 0.5) == y).mean() > 0.9
    cs.CFG10["cols"] = cs.select_cols("all")
    assert len(cs.CFG10["cols"]) == len(cs.ALL_FEATS) and cs.fit10(X[:5], np.ones(5, dtype=int))[0] == "const"


def test_scored_resplit_adds_the_columns():
    rs = cs.ScoredResplit.__new__(cs.ScoredResplit)
    rs.morphs = pc.morpheme_rows("burmish")
    from collections import Counter
    row_n = Counter(m["row"] for m in rs.morphs)
    rs.minfo = {pc.word_id(m): (m["row"], m["k"], row_n[m["row"]]) for m in rs.morphs}
    assert all(n >= 1 for _, _, n in rs.minfo.values()) and any(n > 1 for _, _, n in rs.minfo.values())
    assert len(rs.minfo) == len(rs.morphs)
