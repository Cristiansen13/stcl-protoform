"""Tests for the third improvement round: copy-mechanism GRU, decoding ensembles, Latin lexicon forms,
lexicon-aware re-ranking.   python tests/test_round3.py  (or python -m pytest tests)"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from protorec.data import CognateSet, Vocab  # noqa: E402
from protorec.nn import EnsembleModel, GRUSeq2Seq, beam_search, collate, encode_set, greedy_decode  # noqa: E402

LANGS = ["IT", "FR"]
SETS = [CognateSet("a", list("testa"), {"IT": list("testa"), "FR": list("tête")}),
        CognateSet("b", list("lupus"), {"IT": list("lupo"), "FR": list("loup")})]


def _vocab():
    return Vocab.build(SETS, LANGS)


def _batch(vocab):
    return collate([encode_set(s, vocab, LANGS) for s in SETS], vocab.pad)


def test_copy_gru_is_a_distribution():
    torch.manual_seed(0)
    vocab = _vocab()
    model = GRUSeq2Seq(vocab, len(LANGS), d_emb=16, hidden=16, copy=True)
    batch = _batch(vocab)
    lp = model(batch)                                   # [B, T-1, V] log-probabilities
    assert lp.shape == (2, batch["tgt"].size(1) - 1, len(vocab))
    assert torch.allclose(lp.exp().sum(-1), torch.ones(lp.shape[:2]), atol=1e-4)
    # special tokens (language tags, separator) are never copied
    memory = model.encode(batch)
    assert not memory["copy_mask"][batch["src"] == vocab.sep].any()
    ids, att = greedy_decode(model, batch, max_len=8)
    assert len(ids) == 2 and att.shape[0] == 2
    hyps = beam_search(model, collate([encode_set(SETS[0], vocab, LANGS)], vocab.pad), beam=3)
    assert 1 <= len(hyps) <= 3


def test_ensemble_model_averages_members():
    torch.manual_seed(1)
    vocab = _vocab()
    members = [GRUSeq2Seq(vocab, len(LANGS), d_emb=16, hidden=16), GRUSeq2Seq(vocab, len(LANGS), d_emb=16, hidden=16, copy=True)]
    ens = EnsembleModel(members).eval()
    batch = _batch(vocab)
    mem = ens.encode(batch)
    state = ens.init_state(mem)
    y = torch.full((2,), vocab.bos, dtype=torch.long)
    lp, state, att = ens.step(mem, state, y)
    lps = [m.step(mm, m.init_state(mm), y)[0] for m, mm in zip(members, mem)]
    assert torch.allclose(lp, torch.stack(lps).mean(0), atol=1e-6)
    assert att.shape == (2, batch["src"].size(1))
    ids, _ = greedy_decode(ens, batch, max_len=8)
    assert len(ids) == 2
    hyps = beam_search(ens, collate([encode_set(SETS[1], vocab, LANGS)], vocab.pad), beam=2)
    assert hyps and all(isinstance(sc, float) for _, sc in hyps)
    prob = EnsembleModel(members, mode="prob")
    lp2, _, _ = prob.step(mem, prob.init_state(mem), y)
    assert torch.allclose(lp2.exp().sum(-1), torch.ones(2), atol=1e-4)


def test_latin_lexicon_forms():
    from latin_lexicon import adj_forms, noun_forms, verb_forms
    assert {"oculus", "oculu", "oculum"} <= noun_forms(["ocul", "ocul", "", ""], ["2", "1", "M", "T"])
    assert {"flos", "flore", "florem"} <= noun_forms(["flos", "flor", "", ""], ["3", "1", "M", "T"])
    assert {"vicinitas", "vicinitate"} <= noun_forms(["vicinitas", "vicinitat", "", ""], ["3", "1", "F", "T"])
    v = verb_forms(["am", "am", "amav", "amat"], ["1", "1", "TRANS"])
    assert {"amare", "amans", "amante", "amatus", "amatu", "amatio", "amatione", "amator", "amatore"} <= v
    assert "amari" not in v                                    # passive infinitive only for deponents
    assert "sequi" in verb_forms(["sequ", "sequ", "zzz", "secut"], ["3", "1", "DEP"])
    assert {"bonus", "bona", "bonum", "bonu"} <= adj_forms(["bon", "bon", "meli", "opti"], ["1", "1", "X"])


def test_rerank_with_lexicon():
    from rerank_crf import lex_scores, rerank
    rows = [{"cands": [list("ama"), list("anima")], "scores": [-1.0, -2.0], "daughters": {}}]
    cs = [[0.0, 0.0]]
    assert rerank(rows, cs, 0.0, 2) == [list("ama")]
    lx = lex_scores(rows, {"anima"}, 2)
    assert lx == [[0.0, 1.0]]
    assert rerank(rows, cs, 0.0, 2, lx, mu=0.5) == [list("ama")]
    assert rerank(rows, cs, 0.0, 2, lx, mu=2.0) == [list("anima")]


def test_tta_fusion_keeps_multicharacter_tokens():
    """IPA tokens such as affricates or tone contours span several characters: the fused TTA beams must
    return whole tokens, never their characters."""
    from tta_decode import decode_orders
    torch.manual_seed(2)
    langs = ["Cantonese", "Hakka"]
    sets = [CognateSet("x", ["t͡ɕʰ", "y", "n", "˧˥"], {"Cantonese": ["h", "y", "n", "˧˥"], "Hakka": ["kʰ", "i", "e", "n", "˧˩"]})]
    vocab = Vocab.build(sets, langs)
    model = GRUSeq2Seq(vocab, len(langs), d_emb=16, hidden=16).eval()
    ranked = decode_orders(model, vocab, langs, sets, n_orders=2, beam=3, seed=0)
    assert ranked and ranked[0]
    for cand, score in ranked[0]:
        assert isinstance(cand, tuple) and all(t in vocab.stoi for t in cand), cand
        assert isinstance(score, float)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
