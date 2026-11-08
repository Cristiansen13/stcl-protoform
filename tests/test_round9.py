"""Tests for round 9: partial, morpheme-level cognates (scripts/partial_cognates.py).
python -m pytest tests/test_round9.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
import partial_cognates as pc  # noqa: E402
from protorec.cognates import CognateDetector, Word  # noqa: E402

LANGS = ["A", "B", "C"]


def toy():
    # group g: A has the morpheme twice (in 'water' and in 'tear'), B and C once; group h: one morpheme each
    words = [Word("g:A:pa", "g", "A", ["p", "a"], []), Word("g:A:pa@7.1", "g", "A", ["p", "a"], []), Word("g:B:ba", "g", "B", ["b", "a"], []),
             Word("g:C:pha", "g", "C", ["pʰ", "a"], []), Word("h:A:ku", "h", "A", ["k", "u"], []), Word("h:B:ko", "h", "B", ["k", "o"], [])]
    return words


def test_morpheme_rows_match_the_loader_and_hold_the_extra_occurrences():
    morphs = pc.morpheme_rows("burmish")
    sp, _ = fc.load_family_splits("burmish", 0)
    first = {(m["sid"], m["lang"]): m for m in morphs if m["first"]}
    for s in sp["test"]:
        for l, d in s.daughters.items():
            m = first[(s.id, l)]
            assert m["tokens"] == d and pc.word_id(m) == fc.gold_word_id(s, l)
    assert sum(1 for m in morphs if not m["first"]) > 500            # the other occurrences of a morpheme
    assert all("ProtoBurmish" != m["lang"] for m in morphs)
    cross = {m["sid"] for m in morphs} and len({m["sid"] for m in morphs if len({x["concept"] for x in morphs if x["sid"] == m["sid"]}) > 1})
    assert cross > 100                                                  # cross-semantic cognate sets


def test_propagation_follows_the_same_morpheme():
    words = toy()
    same = pc.same_language_sims(words, 0.5)
    assert same[(0, 1)] == 1.0 and (4, 0) not in same and (0, 4) not in same
    probs = {(0, 2): 0.9, (0, 3): 0.5, (4, 5): 0.8}
    out = pc.propagate(words, probs, same)
    assert out[(1, 2)] == 0.9 and out[(1, 3)] == 0.5 and out[(0, 2)] == 0.9 and (1, 5) not in out


def test_joint_tuning_admits_the_second_morpheme_only_with_same():
    words = toy()
    det = CognateDetector(LANGS)
    probs = {(0, 2): 0.9, (0, 3): 0.8, (2, 3): 0.7, (1, 2): 0.9, (1, 3): 0.8, (0, 1): 1.0, (4, 5): 0.6, (0, 4): 0.1}
    t, d, b, tp, pw = pc.tune9(det, [(words, probs, [True] * 6)], True, 2)
    assert d is not None and b["f"] == 100 and b["exact_sets"] == 100
    t1, d1, b1, _, _ = pc.tune9(det, [(words, probs, [True] * 6)], False, 1)
    assert d1 is None and b1["f"] < 100                                # one morpheme per language cannot hold g
    pc.CFG.update(same=True, mpl=2)
    (t2, d2), b2, _, _ = pc.tune_pooled9(det, [(words, probs, [True] * 6)])
    assert (t2, d2) == (t, d) and b2["f"] == 100


def test_metrics_over_the_round8_words():
    words = toy()
    sets = [type("S", (), {"meta": {"members": [w.id for w in words[:4]]}})(), type("S", (), {"meta": {"members": [w.id for w in words[4:]]}})()]
    groups_first = {"g": frozenset(["g:A:pa", "g:B:ba", "g:C:pha"]), "h": frozenset(["h:A:ku", "h:B:ko"])}
    assert pc.exact_first(sets, groups_first) == 100.0
    gold = type("G", (), {"target": {"g:A:pa": ["p"], "g:A:pa@7.1": ["p"], "g:B:ba": ["p"], "g:C:pha": ["p"], "h:A:ku": ["k"], "h:B:ko": ["k"]}})()
    recons = [{"pred": ["p"]}, {"pred": ["x"]}]
    acc, n = pc.word_acc_first(sets, recons, gold)
    assert n == 5 and abs(acc - 60.0) < 1e-9                            # three of the five round-8 words (the extra one not counted)
    assert pc.is_first("g:A:pa") and not pc.is_first("g:A:pa@7.1")


def test_morpheme_word_list_extends_the_round8_list():
    rs = pc.MorphResplit.__new__(pc.MorphResplit)
    sp, _ = fc.load_family_splits("burmish", 0)
    rs.name, rs.proto = "burmish", "ProtoBurmish"
    rs.langs = sorted({l for sets in sp.values() for s in sets for l in s.daughters})
    rs.kept = {s.id for sets in sp.values() for s in sets}
    rs.morphs = pc.morpheme_rows("burmish")
    det = CognateDetector(rs.langs)
    words, concept_of = rs.word_list(det, sp["test"], True)
    ids = {w.id for w in words}
    gold8 = {fc.gold_word_id(s, l) for s in sp["test"] for l in s.daughters}
    assert gold8 <= ids and len(ids) == len(words)
    extra = [w for w in words if not pc.is_first(w.id)]
    test_ids = {s.id for s in sp["test"]}
    assert extra and any(w.set_id in test_ids for w in extra)
    assert all(w.set_id in test_ids or w.set_id not in rs.kept for w in words)       # no training or dev sets in the list
    slots = {concept_of[w] for w in gold8}
    assert all(concept_of[w.id] in slots for w in words)
    same = pc.same_language_sims(words, 0.5)
    assert any(words[i].set_id == words[j].set_id for i, j in same)                 # the same morpheme in two words
