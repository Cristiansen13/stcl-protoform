"""Tests for round 7: candidates from the n-best lists and doublet-aware re-assembly
(scripts/reassemble_cognates.py --nbest / --doublets).   python -m pytest tests/test_round7.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_cognates as ic  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
from protorec.cognates import CognateDetector, Word  # noqa: E402

LANGS = ["IT", "FR", "ES", "PT", "RO"]
IDS = ["ala:IT:ala", "ala:FR:aile", "ala:PT:ala", "ala:PT:asa", "noctem:ES:noche", "noctem:IT:notte", "insula:FR:ile"]
TOK = {w: list(w.rsplit(":", 1)[1]) for w in IDS}
TARGETS = {"ala": list("ala"), "noctem": list("noctem"), "insula": list("insula")}


def recon(cands, lex=1.0):
    return {"pred": list(cands[0]), "cands": [list(c) for c in cands], "scores": [-1.0] * len(cands), "crf": [], "lex": [lex]}


def fake_logprob(crf, lang, daughter, proto):
    return 0.0 if daughter[0] == proto[0] else -20.0


def toy(monkeypatch):
    monkeypatch.setattr(rc, "crf_logprob", fake_logprob)
    sets = [ic.make_set("a", ["ala:IT:ala", "ala:FR:aile"], TOK, TARGETS),      # reconstructs "alare"
            ic.make_set("b", ["ala:PT:ala"], TOK, TARGETS),                     # "alari" first (NED 0.2), "alare" second
            ic.make_set("c", ["ala:PT:asa"], TOK, TARGETS),                     # "asa" first, far from "alare"; "alare" third
            ic.make_set("d", ["noctem:ES:noche", "noctem:IT:notte"], TOK, TARGETS),
            ic.make_set("e", ["insula:FR:ile"], TOK, TARGETS)]
    recons = [recon(["alare", "alar"]), recon(["alari", "alare", "alla"]), recon(["asa", "assa", "alare"]), recon(["noctem", "nocte"]),
              recon(["insula"])]
    words, idx = rc.words_of(sets)
    return sets, recons, words, idx


def test_make_set_keeps_both_words_of_a_doublet():
    s = ic.make_set("x", ["ala:IT:ala", "ala:PT:asa", "ala:PT:ala", "ala:FR:aile"], TOK, TARGETS)
    assert s.daughters["PT"] == list("ala")                                  # the form closest to the other languages is fed
    assert s.meta["extra_same_language"] == ["ala:PT:asa"] and s.meta["pure"]
    assert len(s.meta["members"]) == 4 and set(s.daughters) == {"IT", "PT", "FR"}
    assert ic.make_set("y", ["ala:IT:ala", "ala:FR:aile"], TOK, TARGETS).meta["extra_same_language"] == []


def test_nbest_links_and_features(monkeypatch):
    sets, recons, words, idx = toy(monkeypatch)
    v1 = rc.SetView(None, sets, recons, LANGS, nbest=1)
    assert rc.linked_sets(v1, 0.2, 1) == {(0, 1)}                            # "alare" ~ "alari" only
    v3 = rc.SetView(None, sets, recons, LANGS, nbest=3)
    assert rc.linked_sets(v3, 0.2, 3) == {(0, 1), (0, 2), (1, 2)}           # "alare" is in c's top 3; b and c share it
    f = dict(zip(rc.FEATS, v3.features(words[idx["ala:IT:ala"]], words[idx["ala:PT:asa"]], 0.0, 0.0)))
    assert f["nb_ned"] == 0.0 and f["nb_shared"] == 1 and f["nb_rank"] == 2 and f["recon_exact"] == 0
    assert f["surf_ned"] > 0 and f["pair"] == v3.pair_id[("IT", "PT")]
    f = dict(zip(rc.FEATS, v3.features(words[idx["ala:PT:ala"]], words[idx["ala:PT:asa"]], 0.0, 0.0)))
    assert f["pair"] == v3.pair_id[("PT", "PT")] and f["pair"] >= 10 and f["same_set"] == 0
    assert f["cross_min"] == 0.0                                             # each derives from the other's set under the fake CRF
    f1 = dict(zip(rc.FEATS, v1.features(words[idx["ala:IT:ala"]], words[idx["ala:PT:asa"]], 0.0, 0.0)))
    assert f1["nb_ned"] == f1["recon_ned"] and f1["nb_shared"] == f1["recon_exact"] and f1["nb_rank"] == 2


def test_doublet_candidates_and_recall(monkeypatch):
    sets, recons, words, idx = toy(monkeypatch)
    v = rc.SetView(None, sets, recons, LANGS, nbest=1)
    key = lambda x, y: (min(idx[x], idx[y]), max(idx[x], idx[y]))  # noqa: E731
    c = rc.candidate_pairs(words, idx, {}, v, 0.2, 1, doublets=False)
    assert key("ala:PT:ala", "ala:PT:asa") not in c                          # no same-language pairs without --doublets
    surface = rc.same_language_pairs(words, 0.6)
    assert key("ala:PT:ala", "ala:PT:asa") in surface and key("ala:IT:ala", "noctem:IT:notte") not in surface
    c = rc.candidate_pairs(words, idx, {}, v, 0.2, 1, doublets=True, surface=surface)
    assert key("ala:PT:ala", "ala:PT:asa") in c                              # a surface doublet candidate
    r = rc.candidate_recall(words, c)
    assert r["gold_same"] == 1 and r["recall_same"] == 100.0 and r["n_same_language"] >= 1
    assert r["gold_cross"] == 6 and 0 < r["recall_cross"] < 100              # ala:FR-ala:PT:asa is not a candidate
    assert rc.parse_sweep("1,5,1d, 5d") == [(1, False), (5, False), (1, True), (5, True)]


def test_doublet_aware_clustering(monkeypatch):
    sets, recons, words, idx = toy(monkeypatch)
    det = CognateDetector(LANGS)
    i = lambda w: idx[w]  # noqa: E731
    probs = {(i("ala:IT:ala"), i("ala:FR:aile")): 0.9, (i("ala:IT:ala"), i("ala:PT:ala")): 0.9, (i("ala:FR:aile"), i("ala:PT:ala")): 0.8,
             (i("ala:IT:ala"), i("ala:PT:asa")): 0.8, (i("ala:FR:aile"), i("ala:PT:asa")): 0.7,
             (i("ala:PT:ala"), i("ala:PT:asa")): 0.75}
    probs = {(min(a, b), max(a, b)): p for (a, b), p in probs.items()}
    strict = det.cluster(words, probs, 0.6, 1)
    assert max(len(c) for c in strict) == 3                                  # one PT word only
    accepted = det.cluster(words, probs, 0.6, 2, doublet_threshold=0.7)
    big = max(accepted, key=len)
    assert len(big) == 4 and {words[j].id for j in big} == {"ala:IT:ala", "ala:FR:aile", "ala:PT:ala", "ala:PT:asa"}
    refused = det.cluster(words, probs, 0.6, 2, doublet_threshold=0.8)       # the same-language pair is below the gate
    assert max(len(c) for c in refused) == 3
    thr, dthr, b = rc.best_threshold(det, words, list(probs), [probs[k] for k in probs], grid=[0.6], dgrid=[0.7, 0.8])
    assert (thr, dthr) == (0.6, 0.7) and b["exact_sets"] > rc.best_threshold(det, words, list(probs), [probs[k] for k in probs], grid=[0.6])[2]["exact_sets"]
    new = [ic.make_set(f"r{k}", [words[j].id for j in c], {w.id: w.tokens for w in words}, TARGETS) for k, c in enumerate(accepted)]
    s = next(s for s in new if len(s.meta["members"]) == 4)
    assert s.meta["extra_same_language"] == ["ala:PT:asa"] and s.daughters["PT"] == list("ala")
    assert isinstance(words[0], Word)
