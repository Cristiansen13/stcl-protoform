"""End-to-end proto-word reconstruction application (command line).

Give the reflexes of a cognate set and get reconstructions from every system
that has been trained for the dataset family, with the Transformer's n-best
list, cross-attention based explanation and, optionally, an LLM opinion.

    python -m protorec.app --it testa --fr tête --ro țeastă --es testa --pt testa
    python -m protorec.app --dataset wikihan --Cantonese "hyːn˧˥" --Mandarin "t͡ɕʰy̯ɛn˨˩" --Hakka "kʰi̯en˧˩"
    python -m protorec.app --it lupo --es lobo --pt lobo --llm qwen2.5:7b
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import torch

from .align import center_star_msa, msa_majority
from .data import DATASETS, ROOT, Vocab, tokenize_ipa, tokenize_orth, CognateSet
from .nn import MODELS, beam_search, collate, encode_set, greedy_decode, load_weights, panphon_matrix

RES = ROOT / "results"


def load_neural(run: Path):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    vocab = Vocab.load(run / "vocab.json")
    langs = cfg["langs"]
    vocab.langs = langs
    vocab.lang2id = {l: i for i, l in enumerate(langs)}
    phon = panphon_matrix(vocab) if cfg.get("phon") else None
    model = MODELS[cfg["model"]](vocab, len(langs), d_emb=cfg["d_model"], hidden=cfg["hidden"], layers=cfg["layers"],
                                 d_model=cfg["d_model"], nhead=cfg["heads"], enc_layers=cfg["layers"],
                                 dec_layers=cfg["layers"], ff=cfg["ff"], dropout=cfg["dropout"], phon=phon, copy=cfg.get("copy", False))
    load_weights(model, run / "model.pt")
    model.eval()
    return cfg, vocab, langs, model


def explain_attention(model, vocab, langs, s: CognateSet, pred: list[str]) -> list[str]:
    """For every predicted token, the source token (and language) with the highest attention."""
    enc = encode_set(s, vocab, langs)
    ids, att = greedy_decode(model, collate([enc], vocab.pad))
    if att is None:
        return []
    src = [vocab.itos[i] for i in enc[0]]
    src_lang = [langs[i] for i in enc[1]]
    out = []
    for t, tok in enumerate(pred):
        j = int(att[0, t].argmax())
        out.append(f"{tok} <- {src[j]} ({src_lang[j]})")
    return out


def reflexes_of(args, info):
    """Reflex prediction (proto -> daughter) with the p2d model of the family:
    python -m protorec.app --reflexes-of noctem"""
    run = None
    for cand in (RES / args.dataset / "p2d_gru_s0", RES / "protorom_raw" / "p2d_gru_s0"):
        if (cand / "model.pt").exists() and DATASETS.get(cand.parent.name, {}).get("family") == info["family"]:
            run = cand
            break
    if run is None:
        raise SystemExit(f"no reflex-prediction model for the {info['family']} family (train one with --task reflex)")
    cfg, vocab, langs, model = load_neural(run)
    tok = tokenize_ipa if info["phonetic"] else tokenize_orth
    toks = tok(args.reflexes_of)
    result = {"etymon": args.reflexes_of, "reflexes": {}}
    for lang in langs:
        s = CognateSet(id="q", target=[], daughters={lang: toks})
        hyps = beam_search(model, collate([encode_set(s, vocab, [lang])], vocab.pad), beam=args.beam)
        result["reflexes"][lang] = [("".join(vocab.decode(h)), round(float(sc), 3)) for h, sc in hyps]
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return result
    print(f"Predicted reflexes of *{args.reflexes_of} (model {run.name}):")
    for lang, cands in result["reflexes"].items():
        print(f"  {lang:10s} {cands[0][0]:14s}  n-best: " + ", ".join(f"{c} ({sc})" for c, sc in cands[:args.beam]))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Proto-word reconstruction from a cognate set")
    ap.add_argument("--dataset", default="protorom", choices=list(DATASETS),
                    help="which trained models / language family to use")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--llm", default=None, help="Ollama model name for an LLM opinion (e.g. qwen2.5:7b)")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    ap.add_argument("--reflexes-of", default=None, metavar="ETYMON",
                    help="the other direction: predict the reflex of this etymon in every language (reflex model)")
    args, unknown = ap.parse_known_args(argv)
    info = DATASETS[args.dataset]
    langs = info["langs"]
    if args.reflexes_of:
        return reflexes_of(args, info)
    # reflexes are given as --<lang> <form>, case-insensitive language codes
    reflexes = {}
    i = 0
    while i < len(unknown):
        if unknown[i].startswith("--") and i + 1 < len(unknown):
            key = unknown[i][2:]
            match = [l for l in langs if l.lower() == key.lower()]
            if match:
                reflexes[match[0]] = unknown[i + 1]
            i += 2
        else:
            i += 1
    if not reflexes:
        ap.error(f"give at least one reflex, e.g. --{langs[0]} <form>")
    tok = tokenize_ipa if info["phonetic"] else tokenize_orth
    s = CognateSet(id="query", target=[], daughters={l: tok(f) for l, f in reflexes.items()})
    result = {"input": reflexes, "systems": {}}

    # 1. alignment-based majority baseline
    rows = center_star_msa(list(s.daughters.values()))
    result["systems"]["msa_majority"] = {"pred": "".join(msa_majority(rows)),
                                         "alignment": {l: "".join(t if t != "\x00" else "-" for t in r)
                                                       for l, r in zip(s.daughters, rows)}}
    # 2. CRF ensemble
    crf_path = RES / args.dataset / "classic" / "crf.pkl"
    if crf_path.exists():
        with open(crf_path, "rb") as f:
            crf = pickle.load(f)
        pred, cands = crf.predict_one(s)
        result["systems"]["crf"] = {"pred": "".join(pred),
                                    "candidates": [("".join(c), round(sc, 3)) for c, sc in cands]}
    # 3. neural models
    for name in ("gru", "transformer"):
        run = RES / args.dataset / f"{name}_s0"
        if name == "transformer" and (RES / args.dataset / "transformer_cont_s0" / "model.pt").exists():
            run = RES / args.dataset / "transformer_cont_s0"   # final two-stage model
        if not (run / "model.pt").exists():
            continue
        cfg, vocab, mlangs, model = load_neural(run)
        hyps = beam_search(model, collate([encode_set(s, vocab, mlangs)], vocab.pad), beam=args.beam)
        cands = [("".join(vocab.decode(h)), round(float(sc), 3)) for h, sc in hyps]
        entry = {"pred": cands[0][0] if cands else "", "candidates": cands}
        if cands:
            entry["attention"] = explain_attention(model, vocab, mlangs, s, vocab.decode(hyps[0][0]))
        result["systems"][name] = entry
    # 4. LLM opinion (retrieval-augmented few-shot) and re-ranking
    if args.llm:
        from .data import read_split
        from .llm import LLMReconstructor, rerank
        train = read_split(args.dataset, "train")
        rec = LLMReconstructor(train, info["family"], model=args.llm, k=8, mode="retrieval")
        r = rec.reconstruct(s)
        result["systems"]["llm_fewshot"] = {"pred": r.pred, "raw": r.raw.strip()}
        if "transformer" in result["systems"]:
            cands = [c for c, _ in result["systems"]["transformer"]["candidates"]]
            choice, raw = rerank(s, cands, info["family"], args.llm, rec.examples_for(s))
            result["systems"]["llm_rerank"] = {"pred": choice, "raw": raw.strip()}

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return result
    print("Reflexes:", ", ".join(f"{l}: {f}" for l, f in reflexes.items()))
    print("-" * 60)
    for name, e in result["systems"].items():
        print(f"{name:14s} -> {e['pred']}")
        if "candidates" in e and len(e["candidates"]) > 1:
            print(" " * 17 + "n-best: " + ", ".join(f"{c} ({sc})" for c, sc in e["candidates"][:5]))
        if "alignment" in e:
            for l, a in e["alignment"].items():
                print(" " * 17 + f"{l:10s} {a}")
        if "attention" in e:
            print(" " * 17 + "attention: " + "; ".join(e["attention"]))
    return result


if __name__ == "__main__":
    main()
