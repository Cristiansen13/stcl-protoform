"""CRF-consistency (and lexicon-aware) re-ranking of neural n-best lists.

The comparative method requires a reconstruction to be *derivable* from every
reflex by regular correspondences.  The per-language CRFs of the classical
ensemble model exactly these correspondences, so we can score every candidate
proto-form p of a neural n-best list by how probable the CRF of language L finds
the label sequence that aligns reflex d_L to p:

    score(p) = log P_seq2seq(p) + lambda * sum_L log P_CRF_L(labels(d_L, p) | d_L) + mu * [p in lexicon]

lambda (and mu, when a Latin lexicon is given with --lexicon, see latin_lexicon.py) are tuned on the
dev set.  This is the idea of the reflex-prediction re-ranker of Lu et al. (2024) realised with models
that already exist, plus the constraint that a Latin etymon should be a Latin word.

    python scripts/rerank_crf.py --dataset protorom --run results/protorom/gru_s0
    python scripts/rerank_crf.py --dataset protorom --run results/protorom_raw/gru_all_s0 --suffix _tta \
        --n_cands 10 --crf results/protorom_raw/classic/crf.pkl --lexicon data/latin_lexicon.json
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.align import align_labels  # noqa: E402
from protorec.classic import word_features  # noqa: E402
from protorec.data import DATASETS  # noqa: E402
from protorec.metrics import evaluate  # noqa: E402


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def crf_logprob(crf, lang, daughter, proto):
    """log P_CRF_L(label sequence aligning daughter -> proto | daughter)."""
    model = crf.models[lang]
    labels = align_labels(daughter, proto)
    feats = word_features(daughter, lang, crf.window)
    tagger = model.tagger_
    tagger.set(feats)
    # labels unseen in training cannot be scored by crfsuite: treat as very unlikely
    known = set(model.classes_)
    if any(l not in known for l in labels):
        return math.log(1e-6)
    p = tagger.probability(labels)
    return math.log(max(p, 1e-12))


def crf_scores(rows, crf, n_cands):
    """Per row, the summed CRF log-probability of every candidate (independent of lambda)."""
    out = []
    for i, r in enumerate(rows):
        row = []
        for c in r["cands"][:n_cands]:
            tot = 0.0
            for lang, d in r["daughters"].items():
                if lang in crf.models and d:
                    tot += crf_logprob(crf, lang, d, c)
            row.append(tot)
        out.append(row)
        if (i + 1) % 500 == 0:
            print(f"  scored {i + 1}/{len(rows)}", flush=True)
    return out


def lex_scores(rows, forms, n_cands):
    """Per row, per candidate: 1 if the candidate is a lexicon word form, else 0."""
    return [[1.0 if "".join(c) in forms else 0.0 for c in r["cands"][:n_cands]] for r in rows]


def rerank(rows, cscores, lam, n_cands, lscores=None, mu=0.0):
    preds = []
    for k, (r, cs) in enumerate(zip(rows, cscores)):
        cands = r["cands"][:n_cands]
        scores = r["scores"][:n_cands]
        lx = lscores[k] if lscores is not None else [0.0] * len(cands)
        best = max(range(len(cands)), key=lambda j: scores[j] + lam * cs[j] + mu * lx[j])
        preds.append(cands[best])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom")
    ap.add_argument("--run", default="results/protorom/gru_s0")
    ap.add_argument("--crf", default=None, help="crf.pkl (default: results/<dataset>/classic/crf.pkl)")
    ap.add_argument("--n_cands", type=int, default=5)
    ap.add_argument("--lams", default="0,0.1,0.2,0.3,0.5,0.7,1,1.5,2,3")
    ap.add_argument("--lexicon", default=None, help="latin_lexicon.json: adds the mu * [candidate in lexicon] term")
    ap.add_argument("--mus", default="0,0.25,0.5,0.75,1,1.5,2,3,4")
    ap.add_argument("--suffix", default="", help="read predictions_{split}{suffix}.jsonl (e.g. _tta)")
    a = ap.parse_args()
    phonetic = DATASETS[a.dataset]["phonetic"]
    crf_path = a.crf or f"results/{a.dataset}/classic/crf.pkl"
    with open(crf_path, "rb") as f:
        crf = pickle.load(f)
    forms = None
    if a.lexicon:
        forms = set(json.loads(Path(a.lexicon).read_text(encoding="utf-8"))["forms"])
        print(f"lexicon: {len(forms):,} forms", flush=True)
    run = Path(a.run)
    dev = load_preds(run / f"predictions_dev{a.suffix}.jsonl")
    test = load_preds(run / f"predictions_test{a.suffix}.jsonl")
    golds_dev = [r["gold"] for r in dev]
    golds_test = [r["gold"] for r in test]
    results = {}
    print("scoring dev candidates with the CRFs...", flush=True)
    cs_dev = crf_scores(dev, crf, a.n_cands)
    lx_dev = lex_scores(dev, forms, a.n_cands) if forms else None
    lams = [float(x) for x in a.lams.split(",")]
    mus = [float(x) for x in a.mus.split(",")] if forms else [0.0]
    best, best_key = None, (-1.0, float("inf"))
    best_crf_only = None
    for mu in mus:
        for lam in lams:
            m = evaluate(rerank(dev, cs_dev, lam, a.n_cands, lx_dev, mu), golds_dev)
            results[f"dev_lam{lam:g}_mu{mu:g}" if forms else f"dev_lam{lam:g}"] = m
            print(f"lambda={lam:<4g} mu={mu:<4g} dev acc {m['acc']:.2f} ped {m['ped']:.3f}", flush=True)
            key = (m["acc"], -m["ped"])
            if key > best_key:
                best, best_key = (lam, mu), key
            if mu == 0 and (best_crf_only is None or key > best_crf_only[1]):
                best_crf_only = (lam, key)
    best_lam, best_mu = best
    print("scoring test candidates with the CRFs...", flush=True)
    cs_test = crf_scores(test, crf, a.n_cands)
    lx_test = lex_scores(test, forms, a.n_cands) if forms else None
    base = evaluate([r["pred"] for r in test], golds_test, phonetic)
    reranked = rerank(test, cs_test, best_lam, a.n_cands, lx_test, best_mu)
    m = evaluate(reranked, golds_test, phonetic)
    tag = "_rerank_lex" if forms else "_rerank_crf"
    with open(run / f"predictions_test{a.suffix}{tag}.jsonl", "w", encoding="utf-8") as f:
        for k, (r, p, cs) in enumerate(zip(test, reranked, cs_test)):
            row = {"id": r["id"], "gold": r["gold"], "pred": p, "cands": r["cands"][:a.n_cands],
                   "crf_scores": cs, "daughters": r["daughters"]}
            if forms:
                row["lex"] = lx_test[k]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    results["best_lambda"] = best_lam
    results["test_base"] = base
    results["test_reranked"] = m
    if forms:
        results["best_mu"] = best_mu
        lam0 = best_crf_only[0]
        results["best_lambda_crf_only"] = lam0
        results["test_crf_only"] = evaluate(rerank(test, cs_test, lam0, a.n_cands), golds_test, phonetic)
        results["lexicon_coverage_test_gold"] = sum("".join(g) in forms for g in golds_test) / len(golds_test)
        print(f"TEST: base acc {base['acc']:.2f} -> CRF only (lambda={lam0:g}) acc {results['test_crf_only']['acc']:.2f} "
              f"-> CRF + lexicon (lambda={best_lam:g}, mu={best_mu:g}) acc {m['acc']:.2f} ped {m['ped']:.3f}")
    else:
        print(f"TEST: base acc {base['acc']:.2f} ped {base['ped']:.3f} -> reranked (lambda={best_lam:g}) "
              f"acc {m['acc']:.2f} ped {m['ped']:.3f}")
    name = f"rerank_lex{a.suffix}.json" if forms else f"rerank_crf{a.suffix}.json"
    (run / name).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
