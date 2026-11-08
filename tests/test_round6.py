"""Tests for round 6: the second-stage detector that sees the set-level reconstructions
(scripts/reassemble_cognates.py).   python -m pytest tests/test_round6.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_cognates as ic  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
from protorec.cognates import CognateDetector  # noqa: E402

LANGS = ["IT", "FR", "ES", "PT", "RO"]
TOK = {"noctem:IT:notte": list("notte"), "noctem:FR:nuit": list("nuit"), "noctem:ES:noche": list("noche"),
       "lactem:PT:leite": list("leite"), "noctem:RO:noapte": list("noapte")}
TARGETS = {"noctem": list("noctem"), "lactem": list("lactem")}


def recon(pred, cands=None, lex=1.0):
    return {"pred": list(pred), "cands": [list(c) for c in (cands or [pred])], "scores": [-1.0], "crf": [], "lex": [lex]}


def fake_logprob(crf, lang, daughter, proto):
    """Derivable when the reflex starts like the reconstruction."""
    return 0.0 if daughter[0] == proto[0] else -20.0


def toy(monkeypatch):
    monkeypatch.setattr(rc, "crf_logprob", fake_logprob)
    sets = [ic.make_set("a", ["noctem:IT:notte", "noctem:FR:nuit"], TOK, TARGETS),
            ic.make_set("b", ["noctem:ES:noche"], TOK, TARGETS),
            ic.make_set("c", ["lactem:PT:leite"], TOK, TARGETS),
            ic.make_set("d", ["noctem:RO:noapte"], TOK, TARGETS)]
    recons = [recon("noctem"), recon("noctem", ["noctem", "nocte"]), recon("lactem", lex=0.0), recon("")]
    words, idx = rc.words_of(sets)
    return sets, recons, words, idx, rc.SetView(None, sets, recons, LANGS)


def test_set_level_features(monkeypatch):
    sets, recons, words, idx, view = toy(monkeypatch)
    f = dict(zip(rc.FEATS, view.features(words[idx["noctem:IT:notte"]], words[idx["noctem:FR:nuit"]], 0.9, 1.0)))
    assert f["same_set"] == 1 and f["recon_exact"] == 1 and f["recon_ned"] == 0 and f["cross_min"] == f["self_min"] == 0.0
    assert f["size_min"] == f["size_max"] == 2 and f["lang_overlap"] == 0 and f["p4"] == 0.9 and f["lex_min"] == 1.0
    f = dict(zip(rc.FEATS, view.features(words[idx["noctem:IT:notte"]], words[idx["noctem:ES:noche"]], 0.0, 0.0)))
    assert f["same_set"] == 0 and f["recon_exact"] == 1 and f["recon_top3"] == 1 and f["cross_min"] == 0.0
    assert (f["size_min"], f["size_max"]) == (1, 2) and f["p4_known"] == 0.0
    f = dict(zip(rc.FEATS, view.features(words[idx["noctem:ES:noche"]], words[idx["lactem:PT:leite"]], 0.1, 1.0)))
    assert f["recon_exact"] == 0 and 0 < f["recon_ned"] < 1 and f["cross_min"] == -20.0 and f["lex_min"] == 0.0
    f = dict(zip(rc.FEATS, view.features(words[idx["noctem:RO:noapte"]], words[idx["noctem:ES:noche"]], 0.1, 1.0)))
    assert f["cross_min"] == rc.FLOOR and f["recon_ned"] == 1.0            # RO's set has no reconstruction
    assert len(view.deriv_cache) > 0                                        # derivabilities are memoised


def test_candidates_cover_current_sets_and_agreeing_reconstructions(monkeypatch):
    sets, recons, words, idx, view = toy(monkeypatch)
    pairs4 = {"noctem:IT:notte|noctem:ES:noche": 0.9, "noctem:IT:notte|lactem:PT:leite": 0.2}
    c = rc.candidate_pairs(words, idx, pairs4, view, agree=0.2)
    key = lambda x, y: (min(idx[x], idx[y]), max(idx[x], idx[y]))  # noqa: E731
    assert c[key("noctem:IT:notte", "noctem:ES:noche")] == (0.9, 1.0)
    assert c[key("noctem:IT:notte", "noctem:FR:nuit")] == (0.0, 0.0)       # inside a current set
    assert c[key("noctem:FR:nuit", "noctem:ES:noche")] == (0.0, 0.0)       # sets a and b agree on "noctem"
    assert key("noctem:FR:nuit", "lactem:PT:leite") not in c                # "lactem" is too far from "noctem"
    assert key("noctem:RO:noapte", "noctem:ES:noche") not in c              # no reconstruction, no agreement
    assert len(c) == 4


def test_reclustering_and_partition_delta(monkeypatch):
    sets, recons, words, idx, view = toy(monkeypatch)
    det = CognateDetector(LANGS)
    i = lambda w: idx[w]  # noqa: E731
    probs = {(i("noctem:IT:notte"), i("noctem:FR:nuit")): 0.9, (i("noctem:IT:notte"), i("noctem:ES:noche")): 0.8,
             (i("noctem:FR:nuit"), i("noctem:ES:noche")): 0.7, (i("noctem:ES:noche"), i("lactem:PT:leite")): 0.2}
    clusters = det.cluster(words, probs, 0.6, 1)
    new = [ic.make_set(f"r{k}", [words[j].id for j in c], TOK, TARGETS) for k, c in enumerate(clusters)]
    big = max(new, key=lambda s: len(s.meta["members"]))
    assert set(big.daughters) == {"IT", "FR", "ES"} and big.meta["pure"]
    assert rc.partition_delta(sets, new) == 1                               # only the enlarged set is new
    assert rc.partition_delta(new, new) == 0
    thr, dthr, b = rc.best_threshold(det, words, list(probs), [probs[k] for k in probs], grid=[0.5, 0.75, 0.95])
    assert thr == 0.5 and dthr is None and b["exact_sets"] == 50.0          # noctem is still missing RO; lactem is exact
    assert {rc.fold_of(g) for g in ("noctem", "lactem", "ala", "casa")} <= {0, 1}
