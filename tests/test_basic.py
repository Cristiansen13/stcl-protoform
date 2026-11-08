"""Quick sanity tests:  python -m pytest tests  (or python tests/test_basic.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protorec.align import GAP, align_labels, center_star_msa, msa_majority, nw_align
from protorec.data import tokenize_ipa, tokenize_orth
from protorec.metrics import bcubed_f, edit_ops, evaluate, ned, ped


def test_tokenize_ipa():
    assert tokenize_ipa("t͡ɕʰy̯ɵn˨˩˧") == ["t͡ɕʰ", "y̯", "ɵ", "n", "˨˩˧"]
    assert tokenize_ipa("kʰwen²") == ["kʰ", "w", "e", "n", "²"]
    assert tokenize_ipa("be˥˩/bɛ˥˩") == ["b", "e", "˥˩"]          # first variant only
    assert tokenize_ipa("xjoŋʷ¹") == ["x", "j", "o", "ŋʷ", "¹"]


def test_tokenize_orth():
    assert tokenize_orth("Absență") == list("absență")
    assert tokenize_orth("Absență", strip=True) == list("absenta")


def test_alignment():
    a, b, _ = nw_align(list("testa"), list("tête"))
    assert len(a) == len(b) and [x for x in a if x != GAP] == list("testa")
    rows = center_star_msa([list("testa"), list("tête"), list("testă")])
    assert len({len(r) for r in rows}) == 1
    assert msa_majority(rows) == list("testa")
    assert align_labels(list("tête"), list("testa")) == ["t", "es", "t", "a"]
    assert align_labels(list("ab-rogar"), list("abrogare"))  # hyphen is a real token, not a gap


def test_metrics():
    assert ped("capu", "caput") == 1 and abs(ned("capu", "caput") - 0.2) < 1e-9
    m = evaluate([list("testa"), list("capu")], [list("testa"), list("caput")])
    assert m["acc"] == 50.0 and m["ped"] == 0.5
    assert bcubed_f(list("kasa"), list("kaza")) == 1.0                     # consistent correspondence
    assert edit_ops(list("capu"), list("caput")) == [("del", GAP, "t")]
    m = evaluate([tokenize_ipa("kʰwen²")], [tokenize_ipa("kʰwan²")], phonetic=True)
    assert 0 < m["fer"] < 0.1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
