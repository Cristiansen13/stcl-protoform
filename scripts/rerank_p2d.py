"""Reflex-prediction re-ranking (Lu et al., LREC-COLING 2024) with an optional CRF-consistency term.

Every candidate proto-form p of a neural n-best list is scored by how well a proto-to-daughter
model regenerates the observed reflexes:

    score(p) = log P_rec(p) + mu * sum_L log P_p2d(d_L | <L> p) / |d_L| + lambda * sum_L log P_CRF_L(labels(d_L, p))

mu and lambda are tuned on the dev set (grid).  P2D log-probabilities are teacher-forced and
length-normalised per reflex, so that long reflexes do not dominate.

    python scripts/rerank_p2d.py --run results/protorom_raw/gru_all_s0 --p2d results/protorom_raw/p2d_gru_s0 \
        --crf results/protorom_raw/classic/crf.pkl --dataset protorom_raw
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.data import DATASETS, CognateSet, Vocab  # noqa: E402
from protorec.metrics import evaluate  # noqa: E402
from protorec.nn import MODELS, collate, encode_set, panphon_matrix  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from rerank_crf import crf_scores, load_preds  # noqa: E402


def load_model(run: Path):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    vocab = Vocab.load(run / "vocab.json")
    langs = cfg["langs"]
    vocab.langs, vocab.lang2id = langs, {l: i for i, l in enumerate(langs)}
    model = MODELS[cfg["model"]](vocab, len(langs), d_emb=cfg["d_model"], hidden=cfg["hidden"], layers=cfg["layers"],
                                 d_model=cfg["d_model"], nhead=cfg["heads"], enc_layers=cfg["layers"],
                                 dec_layers=cfg["layers"], ff=cfg["ff"], dropout=cfg["dropout"],
                                 phon=panphon_matrix(vocab) if cfg.get("phon") else None, copy=cfg.get("copy", False))
    model.load_state_dict(torch.load(run / "model.pt"))
    model.eval()
    return model, vocab, langs


@torch.no_grad()
def p2d_scores(rows, model, vocab, langs, n_cands):
    """Per row, per candidate: sum over reflexes of the length-normalised log P(reflex | <L> candidate)."""
    out = []
    for i, r in enumerate(rows):
        cands = r["cands"][:n_cands]
        items, index = [], []
        for ci, c in enumerate(cands):
            for lang, d in r["daughters"].items():
                if not d or lang not in vocab.lang2id:
                    continue
                s = CognateSet(id="x", target=list(d), daughters={lang: list(c)})
                items.append(encode_set(s, vocab, langs))
                index.append((ci, len(d)))
        scores = [0.0] * len(cands)
        if items:
            batch = collate(items, vocab.pad)
            lp = model(batch)                                   # [B, T-1, V] log-probs
            gold = batch["tgt"][:, 1:]
            tok_lp = lp.gather(2, gold.unsqueeze(2)).squeeze(2)  # [B, T-1]
            mask = gold != vocab.pad
            seq_lp = (tok_lp * mask).sum(1)                      # [B]
            for (ci, L), v in zip(index, seq_lp.tolist()):
                scores[ci] += v / max(1, L + 1)
        out.append(scores)
        if (i + 1) % 500 == 0:
            print(f"  p2d scored {i + 1}/{len(rows)}", flush=True)
    return out


def pick(rows, cs, ps, lam, mu, n_cands):
    preds = []
    for r, c_s, p_s in zip(rows, cs, ps):
        cands = r["cands"][:n_cands]
        scores = r["scores"][:n_cands]
        j = max(range(len(cands)), key=lambda k: scores[k] + lam * c_s[k] + mu * p_s[k])
        preds.append(cands[j])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--run", required=True)
    ap.add_argument("--p2d", required=True, help="run directory of the reflex-prediction model")
    ap.add_argument("--crf", default=None, help="crf.pkl for the CRF-consistency term (optional)")
    ap.add_argument("--n_cands", type=int, default=5)
    ap.add_argument("--lams", default="0,0.3,0.5,0.7,1,1.5")
    ap.add_argument("--mus", default="0,0.5,1,2,3,5,8")
    ap.add_argument("--suffix", default="", help="read predictions_{split}{suffix}.jsonl (e.g. _tta)")
    a = ap.parse_args()
    phonetic = DATASETS[a.dataset]["phonetic"]
    run = Path(a.run)
    dev, test = load_preds(run / f"predictions_dev{a.suffix}.jsonl"), load_preds(run / f"predictions_test{a.suffix}.jsonl")
    gd, gt = [r["gold"] for r in dev], [r["gold"] for r in test]
    model, vocab, langs = load_model(Path(a.p2d))
    print("scoring with the reflex-prediction model...", flush=True)
    pd_, pt = p2d_scores(dev, model, vocab, langs, a.n_cands), p2d_scores(test, model, vocab, langs, a.n_cands)
    if a.crf:
        with open(a.crf, "rb") as f:
            crf = pickle.load(f)
        print("scoring with the CRFs...", flush=True)
        cd, ct = crf_scores(dev, crf, a.n_cands), crf_scores(test, crf, a.n_cands)
        lams = [float(x) for x in a.lams.split(",")]
    else:
        cd = [[0.0] * a.n_cands for _ in dev]
        ct = [[0.0] * a.n_cands for _ in test]
        lams = [0.0]
    mus = [float(x) for x in a.mus.split(",")]
    results, best = {}, (None, -1)
    for lam, mu in itertools.product(lams, mus):
        m = evaluate(pick(dev, cd, pd_, lam, mu, a.n_cands), gd)
        results[f"dev_lam{lam:g}_mu{mu:g}"] = m
        if m["acc"] > best[1]:
            best = ((lam, mu), m["acc"])
    lam, mu = best[0]
    print("best on dev: lambda", lam, "mu", mu, "acc", round(best[1], 2))
    for name, (l, u) in {"base": (0, 0), "crf_only": (max(lams), 0) if a.crf else (0, 0), "p2d_only": (0, best[0][1] or 1),
                         "combined": (lam, mu)}.items():
        if name == "crf_only" and a.crf:   # best lambda with mu = 0
            l = max(lams, key=lambda x: results[f"dev_lam{x:g}_mu0"]["acc"])
        if name == "p2d_only":
            u = max(mus, key=lambda x: results[f"dev_lam0_mu{x:g}"]["acc"])
        m = evaluate(pick(test, ct, pt, l, u, a.n_cands), gt, phonetic)
        results[f"test_{name}"] = m | {"lambda": l, "mu": u}
        print(f"TEST {name:9s} (lambda={l:g}, mu={u:g}): acc {m['acc']:.2f} ped {m['ped']:.3f}")
    preds = pick(test, ct, pt, lam, mu, a.n_cands)
    with open(run / f"predictions_test{a.suffix}_rerank_p2d.jsonl", "w", encoding="utf-8") as f:
        for r, p in zip(test, preds):
            f.write(json.dumps({"id": r["id"], "gold": r["gold"], "pred": p, "cands": r["cands"][:a.n_cands],
                                "daughters": r["daughters"]}, ensure_ascii=False) + "\n")
    (run / f"rerank_p2d{a.suffix}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
