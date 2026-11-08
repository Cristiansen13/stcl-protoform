"""Tests for round 12: SCA inside the chain (scripts/sca_chain.py).
python -m pytest tests/test_round12.py"""
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
import sca_chain as sc  # noqa: E402
from protorec.cognates import FEATURES, Word  # noqa: E402

LANGS = ["A", "B", "C"]


class StubDistances:
    """Distances by the forms alone: the SCA column is 1 for different first tokens, 0 otherwise; LexStat = 0.5."""

    def __init__(self):
        self.calls = 0

    def pair(self, a, b):
        self.calls += 1
        return [0.0 if a.tokens[0] == b.tokens[0] else 1.0, 0.5]


def toy_words():
    ids = [("g1", "A", "pa"), ("g1", "B", "pa"), ("g1", "C", "ba"), ("g2", "A", "ku"), ("g2", "B", "ko"), ("d", "C", "ki")]
    return [Word(f"{g}:{l}:{f}", g, l, list(f), []) for g, l, f in ids]


def test_distance_score_is_one_minus_the_column():
    X = np.array([[0.0, 0.2], [0.0, 0.9], [0.0, 1.4]])
    p = sc.DistanceScore(1).predict_proba(X)
    assert np.allclose(p[:, 1], [0.8, 0.1, 0.0]) and np.allclose(p.sum(axis=1), 1.0)


def test_unsupervised_detector_scores_pairs_by_the_distance_without_training():
    det = sc.ScaDetector(LANGS, feature_set="sca", dist=StubDistances())
    assert det.feature_set == "surface" and det.with_dist and det.unsup == "sca_dist"
    assert det.fit([]) is det and isinstance(det.clf, sc.DistanceScore)
    words = toy_words()
    assert len(det.features(words[0], words[1])) == len(FEATURES) + len(sc.DIST_FEATS)
    probs = det.pair_probs(words)
    assert probs[(0, 1)] == 1.0 and probs[(3, 4)] == 1.0            # pa / pa, ku / ko: the same first token
    assert all(p == 0.0 for (i, j), p in probs.items() if words[i].tokens[0] != words[j].tokens[0])
    det2 = sc.ScaDetector(LANGS, feature_set="surface", dist=StubDistances())
    assert not det2.with_dist and len(det2.features(words[0], words[1])) == len(FEATURES)


def test_second_stage_model_uses_every_column():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.random((n, 23))
    X[:, 16] = rng.integers(0, 3, n)                                  # the categorical pair column of rounds 6-7
    y = (X[:, 22] > 0.5).astype(int)                                  # only the last column (lex_dist) separates
    m = sc.fit12(X, y)
    p = sc.predict12(m, X)
    assert ((p > 0.5) == y).mean() > 0.95
    assert sc.fit12(X, np.ones(n, dtype=int))[0] == "const"
    assert len(m[1]) == 23


def test_forced_first_stage_overrides_the_dev_choice():
    rs = sc.ScaResplit.__new__(sc.ScaResplit)
    rs.stage1 = {"all": {"dev": {"f": 90.0}}, "sca": {"dev": {"f": 80.0}}}
    assert rs.choose_stage1(SimpleNamespace(stage1="all,sca", force_stage1=None)) == "all"
    assert rs.choose_stage1(SimpleNamespace(stage1="all,sca", force_stage1="sca")) == "sca"
    base = fc.Resplit.__new__(fc.Resplit)
    base.stage1 = rs.stage1
    assert base.choose_stage1(SimpleNamespace(stage1="all,sca")) == "all"


def test_family_distances_match_lingpy_clustering_distances():
    _, langs = fc.load_family_splits("purus", 0)
    dist = sc.Distances("purus", langs, "word", runs=100, seed=0)
    lex = dist.lex
    c = sorted(lex.rows)[0]
    idx = lex.get_list(row=c, flat=True)
    for method in ("sca", "lexstat"):
        M = list(lex._get_matrices(concept=c, method=method))[0]
        for p, q in itertools.combinations(range(len(idx)), 2):
            assert abs(dist.distance(method, idx[p], idx[q]) - M[p][q]) < 1e-9
    wid = lex[idx[0], "wid"]
    w = Word(wid, wid.split(":")[0], lex[idx[0], "doculect"], list(lex[idx[0], "tokens"]), [])
    assert max(abs(x) for x in dist.pair(w, w)) < 1e-9 and dist.n_fallback == 0
    other = Word("x:Z:pa", "x", "Z", ["p", "a"], [])
    d = dist.pair(w, other)
    assert dist.n_fallback == 1 and d[0] == d[1] and 0.0 <= d[0] <= 1.0
    assert dist.pair(other, w) is d                                   # symmetric and cached


def test_pairwise_sca_distance_is_symmetric_and_zero_on_itself():
    pd = sc.PairwiseDistances()
    a, b = Word("g:IT:casa", "g", "IT", list("casa"), []), Word("g:FR:maison", "g", "FR", list("maison"), [])
    assert pd.pair(a, a) == [0.0, 0.0]
    d = pd.pair(a, b)
    assert d == pd.pair(b, a) and 0.0 < d[0] <= 1.0 and d[0] == d[1]
    assert pd.pair(a, Word("g:ES:caza", "g", "ES", list("caza"), []))[0] < d[0]      # s / z share a sound class


def test_slot_negatives_are_cross_language_pairs_of_one_slot_with_different_ids():
    rs = sc.ScaResplit.__new__(sc.ScaResplit)
    rs.splits, rs.langs = fc.load_family_splits("purus", 0)
    rs.kept = {s.id for sets in rs.splits.values() for s in sets}
    rs.rows = fc.parse_rows("purus")
    rs.proto = fc.LISTREC["purus"][1]
    neg = rs.slot_negatives()
    assert neg
    train_ids = {s.id for s in rs.splits["train"]}
    held = {s.id for sp in ("dev", "test") for s in rs.splits[sp]}
    concept = {(sid, doc): c for (sid, doc), (c, toks) in rs.rows.items()}
    held_slots = {concept[(s.id, l)] for s in rs.splits["dev"] + rs.splits["test"] for l in s.daughters if (s.id, l) in concept}
    for sa, la, ta, sb, lb, tb in neg:
        assert la != lb and sa != sb and concept[(sa, la)] == concept[(sb, lb)]
        assert sa not in held and sb not in held
        assert sa in train_ids or sb in train_ids
        if sa not in rs.kept or sb not in rs.kept:                 # a distractor: only from a slot without a held-out set
            assert concept[(sa, la)] not in held_slots


def test_fit_with_slot_negatives_adds_the_pairs():
    from protorec.data import CognateSet
    train = [CognateSet(id=f"s{k}", target=["p"], daughters={"A": list(f"p{k}a"), "B": list(f"p{k}o"), "C": list(f"b{k}a")}) for k in range(6)]
    sc.CFG12["slot_negatives"] = [("s0", "A", ["p", "0", "a"], "x1", "B", ["m", "i"]), ("s1", "B", ["p", "1", "o"], "x2", "C", ["n", "u"])]
    try:
        det = sc.ScaDetector(["A", "B", "C"], feature_set="surface_sca_cs", dist=StubDistances()).fit(train, n_anchor=6, verbose=False)
    finally:
        sc.CFG12["slot_negatives"] = []
    assert det.cs and det.n_slot_negatives == 2 and det.clf is not None and not isinstance(det.clf, sc.DistanceScore)
    words = det.words_of(train)
    assert det.pair_probs(words)


def test_extra_columns_carry_the_distances_and_the_round8_probability():
    words = toy_words()
    rs = SimpleNamespace(state={"test": {"words": words, "p_all": {(0, 1): 0.9, (3, 4): 0.4}}})
    keys = [(0, 1), (1, 0), (3, 4), (0, 2)]
    old = (sc.CFG12["dist"], sc.CFG12["stage2"])
    sc.CFG12["dist"], sc.CFG12["stage2"] = StubDistances(), "dist_all"
    try:
        X = sc.extra_columns(rs, "test", keys)
        assert X.shape == (4, 3) and list(X[:, 2]) == [0.9, 0.9, 0.4, 0.0] and list(X[:, 1]) == [0.5] * 4
        sc.CFG12["stage2"] = "dist"
        assert sc.extra_columns(rs, "test", keys).shape == (4, 2)
    finally:
        sc.CFG12["dist"], sc.CFG12["stage2"] = old
