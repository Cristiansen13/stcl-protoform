"""Tests for round 5: the split / merge moves of the iterated assembly-and-reconstruction loop and its
word-level evaluation (scripts/iterate_cognates.py).   python -m pytest tests/test_round5.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_cognates as ic  # noqa: E402
from protorec.data import CognateSet  # noqa: E402

TOK = {"noctem:IT:notte": list("notte"), "noctem:FR:nuit": list("nuit"), "noctem:RO:noapte": list("noapte"),
       "noctem:ES:noche": list("noche"), "noctem:PT:noite": list("noite"), "lactem:ES:leche": list("leche"),
       "nota:IT:nota": list("nota")}
TARGETS = {"noctem": list("noctem"), "lactem": list("lactem"), "nota": list("nota")}


def recon(pred, cands=None):
    return {"pred": list(pred), "cands": [list(c) for c in (cands or [pred])], "scores": [], "crf": [], "lex": []}


def test_merge_joins_agreeing_sets_without_a_common_language():
    sets = [ic.make_set("a", ["noctem:IT:notte", "noctem:FR:nuit"], TOK, TARGETS),
            ic.make_set("b", ["noctem:RO:noapte", "noctem:ES:noche"], TOK, TARGETS),
            ic.make_set("c", ["lactem:ES:leche"], TOK, TARGETS),
            ic.make_set("d", ["noctem:PT:noite"], TOK, TARGETS),
            ic.make_set("f", ["nota:IT:nota"], TOK, TARGETS)]
    recons = [recon("noctem"), recon("noctem"), recon("lactem"), recon("noctem"), recon("noctem")]
    out, n, right = ic.merge_sets(sets, recons, "exact", {}, TOK, TARGETS)
    assert n == 2 and right == 2 and len(out) == 3
    big = max(out, key=lambda s: len(s.meta["members"]))
    assert set(big.daughters) == {"IT", "FR", "RO", "ES", "PT"} and big.meta["pure"]
    assert any(s.meta["members"] == ["nota:IT:nota"] for s in out)        # IT already taken: stays apart
    assert ic.merge_sets(sets, recons, None, {}, TOK, TARGETS)[1] == 0
    # the softer criterion: each reconstruction in the other's top 3
    recons[1] = recon("noctis", ["noctis", "noctem"])
    assert ic.merge_sets(sets, recons, "exact", {}, TOK, TARGETS)[1] == 1    # only d joins a
    assert ic.merge_sets(sets, recons, "top3", {}, TOK, TARGETS)[1] == 1     # a's "noctem" is in b's top 3, not the converse
    recons[0] = recon("noctem", ["noctem", "noctis"])
    assert ic.merge_sets(sets, recons, "top3", {}, TOK, TARGETS)[1] == 2


def test_split_takes_out_underivable_members(monkeypatch):
    sets = [ic.make_set("a", ["noctem:IT:notte", "noctem:FR:nuit", "lactem:ES:leche"], TOK, TARGETS)]
    recons = [recon("noctem")]
    monkeypatch.setattr(ic, "crf_logprob", lambda crf, lang, d, p: -20.0 if "".join(d) == "leche" else -1.0)
    out, n_split, n_out, n_right = ic.split_sets(sets, recons, None, -8.0, TOK, TARGETS)
    assert n_split == 1 and n_out == 1 and n_right == 1 and len(out) == 2
    assert sorted(len(s.meta["members"]) for s in out) == [1, 2] and all(s.meta["pure"] for s in out)
    assert ic.split_sets(sets, recons, None, None, TOK, TARGETS)[1] == 0          # no threshold: no move
    assert ic.split_sets(sets, recons, None, -30.0, TOK, TARGETS)[1] == 0         # nothing below
    monkeypatch.setattr(ic, "crf_logprob", lambda crf, lang, d, p: -20.0)
    assert ic.split_sets(sets, recons, None, -8.0, TOK, TARGETS)[1] == 0          # never empty a set


def test_word_level_evaluation_by_set_kind():
    gold = ic.Gold([CognateSet("1", list("noctem"), {"IT": list("notte"), "FR": list("nuit"), "ES": list("noche")},
                               meta={"etymon": "noctem"}),
                    CognateSet("2", list("lactem"), {"ES": list("leche")}, meta={"etymon": "lactem"})])
    sets = [ic.make_set("a", ["noctem:IT:notte", "noctem:FR:nuit"], TOK, TARGETS),     # pure, partial
            ic.make_set("b", ["lactem:ES:leche"], TOK, TARGETS),                         # pure, complete
            ic.make_set("c", ["noctem:ES:noche"], TOK, TARGETS)]                         # pure, partial
    m = gold.evaluate(sets, [recon("noctem"), recon("lactem"), recon("noctis")])
    assert m["n_words"] == 4 and abs(m["word_acc"] - 75.0) < 1e-9 and m["mixed_sets_pct"] == 0
    assert m["by_kind"]["complete"] == {"n": 1, "acc": 100.0} and m["by_kind"]["partial"]["n"] == 3
    assert abs(m["exact_sets"] - 50.0) < 1e-9 and abs(m["set_acc"] - 200 / 3) < 1e-9
    mixed = [ic.make_set("a", ["noctem:IT:notte", "lactem:ES:leche"], TOK, TARGETS)]
    m = gold.evaluate(mixed, [recon("noctem")])
    assert m["mixed_sets_pct"] == 100 and m["by_kind"]["mixed"] == {"n": 2, "acc": 50.0}


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
