"""Round 13: slot-trained first stage (no held-out word in the training lists, out-of-fold folds by concept)."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import slot_chain as s13  # noqa: E402


def test_concept_fold_is_deterministic_and_in_range():
    for c in ("water", "two", "fire", "ŋa"):
        k = s13.concept_fold(c, 5)
        assert 0 <= k < 5 and k == s13.concept_fold(c, 5)


def test_slot_variants_registered():
    for v in ("slot_surface", "slot_nocrf", "slot", "slot_is"):
        assert v in s13.sc.VARIANTS and s13.sc.VARIANTS[v][1] is True


def test_slot_lists_hold_no_held_out_word():
    rs = s13.SlotResplit.__new__(s13.SlotResplit)
    import families_cognates as fc
    rs.name, rs.r, rs.proto = "purus", 0, fc.LISTREC["purus"][1]
    rs.splits, rs.langs = fc.load_family_splits("purus", 0)
    rs.kept = {s.id for sets in rs.splits.values() for s in sets}
    rs.rows = fc.parse_rows("purus")
    held = {s.id for sp in ("dev", "test") for s in rs.splits[sp]}
    train = {s.id for s in rs.splits["train"]}
    held_concepts = {rs.rows[(s.id, l)][0] for sp in ("dev", "test") for s in rs.splits[sp] for l in s.daughters if (s.id, l) in rs.rows}
    lists = rs.slot_lists()
    assert lists
    for concept, items in lists:
        for sid, lang, toks in items:
            assert sid not in held
            assert lang != rs.proto and toks
            if sid not in train:            # a distractor: only in a slot without a held-out set
                assert sid not in rs.kept and concept not in held_concepts


def test_slot_detector_fits_on_a_tiny_list():
    langs = ["A", "B", "C"]
    s13.CFG13.update(slot_lists=[("c1", [("g1", "A", list("pata")), ("g1", "B", list("pada")), ("g2", "C", list("kum"))]),
                                 ("c2", [("g3", "A", list("sel")), ("g3", "C", list("sil")), ("g4", "B", list("mor"))])],
                     set_concept={}, fold_models={}, train_report={})

    class D:                                  # distances stand-in: normalised edit distance for both columns
        def pair(self, a, b):
            from protorec.cognates import ned
            d = ned(a.tokens, b.tokens)
            return [d, d]
    det = s13.SlotDetector(langs, crf=None, feature_set="slot_surface", dist=D()).fit([], verbose=False)
    rep = s13.CFG13["train_report"]["slot_surface"]
    assert rep["n_pairs"] == 6 and rep["n_pos"] == 2
    from protorec.cognates import Word
    p = det.clf.predict_proba([det.features(Word("x:A:pata", "x", "A", list("pata"), []), Word("y:B:pada", "y", "B", list("pada"), []))])
    assert p.shape == (1, 2)
