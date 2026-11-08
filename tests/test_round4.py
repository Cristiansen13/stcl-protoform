"""Tests for round 4: sound-law rule books, cognate detection / set assembly, the List et al. (2022)
family loader and the random re-splits.   python tests/test_round4.py  (or python -m pytest tests)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.cognates import CognateDetector, PMIScorer, Word, bcubed, ned, pairwise_eval  # noqa: E402
from protorec.data import DATASETS, LISTREC, CognateSet, load_listrec, split_random  # noqa: E402
from protorec.soundlaws import NONE, RuleBook, correspondences, format_ctx, tclass  # noqa: E402

LANGS = ["IT", "ES"]
TRAIN = [CognateSet("1", list("noctem"), {"IT": list("notte"), "ES": list("noche")}),
         CognateSet("2", list("lactem"), {"IT": list("latte"), "ES": list("leche")}),
         CognateSet("3", list("factum"), {"IT": list("fatto"), "ES": list("hecho")}),
         CognateSet("4", list("octo"), {"IT": list("otto"), "ES": list("ocho")}),
         CognateSet("5", list("tectum"), {"IT": list("tetto"), "ES": list("techo")}),
         CognateSet("6", list("lupus"), {"IT": list("lupo"), "ES": list("lobo")}),
         CognateSet("7", list("caput"), {"IT": list("capo"), "ES": list("cabo")}),
         CognateSet("8", list("amicus"), {"IT": list("amico"), "ES": list("amigo")})]


def test_correspondences_cover_every_proto_token():
    units = correspondences(list("notte"), list("noctem"))
    assert [y for y, _ in units] == list("noctem")
    outs = ["".join(o) if o else NONE for _, o in units]
    assert "".join(x for x in outs if x != NONE) == "notte"       # the daughter is fully distributed
    assert outs[-1] == NONE                                         # final -m lost
    assert tclass("a") == "V" and tclass("t") == "C" and tclass("˧˥") == "T" and tclass("#") == "#"
    assert format_ctx("lr", "o|t") == "o _ t" and format_ctx("L", "V") == "V _"


def test_rulebook_learns_ct_to_tt_and_flags_irregular():
    rb = RuleBook(LANGS, min_count=2).fit(TRAIN)
    rows = rb.explain("IT", list("notte"), list("noctem"))
    c = next(r for r in rows if r["proto"] == "c")
    assert c["outcome"] == "t" and c["regular"] and c["p"] >= 0.5     # c -> t before t is the rule
    rules = {r["proto"]: r for r in rb.rules("IT", min_count=2, min_p=0.5)}
    # c -> t is the majority outcome in this toy corpus (5 of 7), c -> c the conditioned exception
    assert rules["c"]["default"] == "t" and any(cd["outcome"] == "c" for cd in rules["c"]["conditioned"])
    # an irregular reflex: Latin c kept before t
    rows = rb.explain("IT", list("nocte"), list("noctem"))
    c = next(r for r in rows if r["proto"] == "c")
    assert not c["regular"]
    assert rb.regularity("IT", list("notte"), list("noctem")) > rb.regularity("IT", list("nocte"), list("noctem"))
    # JSON round trip
    p = ROOT / "results" / "_test_rulebook.json"
    rb.save(p)
    rb2 = RuleBook.load(p)
    p.unlink()
    assert rb2.explain("IT", list("notte"), list("noctem")) == rb.explain("IT", list("notte"), list("noctem"))


def test_pmi_prefers_regular_correspondences():
    pmi = PMIScorer().fit(TRAIN, LANGS)
    assert pmi.pmi[("IT", "ES")][("t", "c")] > pmi.pmi[("IT", "ES")].get(("t", "o"), -5)   # IT tt ~ ES ch
    s_cog, _ = pmi.score("IT", list("otto"), "ES", list("ocho"))
    s_non, _ = pmi.score("IT", list("otto"), "ES", list("lobo"))
    assert s_cog > s_non


def test_detector_clusters_with_one_word_per_language():
    det = CognateDetector(LANGS, crf=None, feature_set="nocrf")
    det.fit(TRAIN, n_anchor=16, hard=2, easy=2, verbose=False)
    words = det.words_of(TRAIN)
    probs = det.pair_probs(words)
    assert probs and all(0.0 <= p <= 1.0 for p in probs.values())
    clusters = det.cluster(words, probs, 0.0)                         # merge everything allowed
    for c in clusters:
        assert len({words[i].lang for i in c}) == len(c)              # never two words of one language
    b = bcubed(words, clusters)
    assert 0 <= b["f"] <= 100 and b["n_gold_sets"] == len(TRAIN)
    pw = pairwise_eval(words, probs, 0.5)
    assert pw["n_gold_pairs"] == len(TRAIN) and 0 <= pw["f1"] <= 100
    assert ned(list("ab"), list("ab")) == 0.0 and ned([], []) == 0.0


def test_listrec_loader_and_resplit():
    assert set(LISTREC) <= set(DATASETS) and "purus_r0" in DATASETS
    sets = load_listrec("purus")
    assert len(sets) == 199 and all(len(s.daughters) >= 2 and s.target for s in sets)   # List et al.'s count
    assert all("/" not in t for s in sets for t in s.target)                             # normalised tokens
    sp = split_random(sets, seed=0)
    assert sum(len(v) for v in sp.values()) == len(sets) and len(sp["test"]) == 20
    ids = [s.id for v in sp.values() for s in v]
    assert len(set(ids)) == len(ids)
    assert split_random(sets, seed=0)["test"][0].id == sp["test"][0].id                 # deterministic


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_crf_predictions_keep_multi_character_tokens():
    """Regression: predicted labels concatenate proto tokens; on phonetic data (tones '⁵¹', aspirates 'kʰ')
    they must be re-split into the proto tokens seen in training, not into characters."""
    from protorec.classic import CRFReconstructor, split_proto_tokens
    vocab = {"k", "kʰ", "a", "⁵¹", "ŋʷ", "平"}
    assert split_proto_tokens("kʰa⁵¹", vocab, 2) == ["kʰ", "a", "⁵¹"]
    assert split_proto_tokens("ŋʷa平", vocab, 2) == ["ŋʷ", "a", "平"]
    assert split_proto_tokens("kat", None, 1) == ["k", "a", "t"]            # orthographic / old models
    sets = [CognateSet(str(i), ["kʰ", v, "⁵¹"], {"A": ["kʰ", v, "⁵⁵"], "B": ["k", v, "³³"]})
            for i, v in enumerate("aeiou" * 3)]
    crf = CRFReconstructor(["A", "B"], max_iter=30).fit(sets, verbose=False)
    pred, _ = crf.predict_one(sets[0])
    assert pred == ["kʰ", "a", "⁵¹"], pred
