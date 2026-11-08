"""Tests for round 11: the LingPy baselines on the project's lists (scripts/lingpy_baselines.py).
python -m pytest tests/test_round11.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
import lingpy_baselines as lb  # noqa: E402
import partial_cognates as pc  # noqa: E402
from protorec.cognates import CognateDetector, Word  # noqa: E402


def test_merge_same_morphemes_is_transitive_and_optional():
    assign = {"a1": 1, "a2": 2, "a3": 3, "b1": 4}
    forms = {"a1": ("A", ["p", "a"]), "a2": ("A", ["p", "a"]), "a3": ("A", ["p", "o"]), "b1": ("B", ["p", "a"])}
    assert lb.merge_same_morphemes(assign, forms, None) == assign                        # Partial as published
    m0 = lb.merge_same_morphemes(assign, forms, 0.0)
    assert m0["a1"] == m0["a2"] and m0["a3"] != m0["a1"] and m0["b1"] != m0["a1"]         # identical morphemes of one language only
    m5 = lb.merge_same_morphemes(assign, forms, 0.5)
    assert m5["a1"] == m5["a2"] == m5["a3"] and m5["b1"] != m5["a1"]                      # p a ~ p o within NED 0.5, transitively


def test_induced_partition_exact_and_pairs():
    words = [Word("g:A:pa", "g", "A", ["p", "a"], []), Word("g:B:ba", "g", "B", ["b", "a"], []),
             Word("h:A:mi", "h", "A", ["m", "i"], []), Word("h:B:mi", "h", "B", ["m", "i"], [])]
    clusters, miss = lb.induced(words, {"g:A:pa": 7, "g:B:ba": 7, "h:A:mi": 9})          # h:B:mi unknown to LingPy
    assert miss == 1 and sorted(map(len, clusters)) == [1, 1, 2]
    assert lb.exact_of(words, clusters, {"g": frozenset({"g:A:pa", "g:B:ba"}), "h": frozenset({"h:A:mi", "h:B:mi"})}) == 50.0
    assert lb.pairs_of(clusters) == {(0, 1): 1.0}


def test_tune_prefers_the_best_pooled_partition_over_kept_words():
    words = [Word("g:A:pa", "g", "A", ["p", "a"], []), Word("g:B:ba", "g", "B", ["b", "a"], []),
             Word("h:A:mi", "h", "A", ["m", "i"], []), Word("h:B:mi", "h", "B", ["m", "i"], [])]
    parts = {(0.3, None): {w.id: 1 for w in words},                                      # everything in one set
             (0.5, None): {"g:A:pa": 1, "g:B:ba": 1, "h:A:mi": 2, "h:B:mi": 2},            # the gold
             (0.7, None): {w.id: k for k, w in enumerate(words)}}                          # singletons
    key, b = lb.tune([(words, [True] * 4)], parts, list(parts))
    assert key == (0.5, None) and abs(b["f"] - 100.0) < 1e-9
    key, b = lb.tune([(words, [True, True, False, False])], parts, [(0.3, None), (0.7, None)])   # the h words masked out
    assert key == (0.3, None) and b["n_words"] == 2 and b["r"] == 100.0 and b["p"] < 100.0


def test_family_wordlist_carries_the_round8_word_ids():
    splits, langs = fc.load_family_splits("purus", 0)
    D = lb.family_wordlist("purus", langs)
    assert D[0] == ["doculect", "concept", "tokens", "wid"]
    wids = {v[3] for k, v in D.items() if k}
    words = CognateDetector(langs, feature_set="surface").words_of(splits["test"])
    assert words and all(w.id in wids for w in words)
    assert all(isinstance(v[2], list) and v[0] in langs for k, v in D.items() if k)


def test_family_morpheme_wordlist_carries_the_round9_ids():
    splits, langs = fc.load_family_splits("burmish", 0)
    D = lb.family_morpheme_wordlist("burmish", langs)
    assert D[0] == ["doculect", "concept", "tokens", "wids"]
    expect = {pc.word_id(m) for m in pc.morpheme_rows("burmish") if m["lang"] in langs}
    got = [w for k, v in D.items() if k for w in v[3]]
    assert set(got) == expect and len(got) == len(expect)
    for k, v in D.items():
        if k:
            assert v[2].count("+") == len(v[3]) - 1 and "+" not in (v[2][0], v[2][-1])
