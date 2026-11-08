"""Final ensembles of the third improvement round (ProtoRom test set).

Every component is the strongest pipeline available for it: test-time augmentation and CRF + lexicon
re-ranking where they exist, CRF re-ranking otherwise.  Components:
  * augmented GRU seeds 0, 1, 2, the three-seed decoding ensemble, the continued seed 0, the copy GRU
  * augmented Transformer on word forms, word-form GRU, 2-stage Transformer, word-form CRF ensemble
Writes results/protorom/ensemble3.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protorec.metrics import evaluate  # noqa: E402

RES = ROOT / "results"


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


def best_of(run, suffixes=("_tta_rerank_lex", "_tta_rerank_crf", "_rerank_lex", "_rerank_crf", "_tta", "")):
    for suf in suffixes:
        d = load(RES / run / f"predictions_test{suf}.jsonl")
        if d:
            return d, suf or "(plain)"
    return None, None


systems, sources = {}, {}
candidates = [("protorom_raw/gru_all_ens", "3-seed decoding ensemble"),
              ("protorom_raw/gru_tr_ens4", "3 GRU seeds + Transformer decoding ensemble"),
              ("protorom_raw/ens5", "5-model decoding ensemble (continued seed 0, seeds 1, 2, copy GRU, Transformer)"),
              ("protorom_raw/gru_all_ens4", "continued GRU + seeds 1, 2 + copy GRU decoding ensemble"),
              ("protorom_raw/gru_all_s0", "aug GRU seed 0"),
              ("protorom_raw/gru_all_s1", "aug GRU seed 1"),
              ("protorom_raw/gru_all_s2", "aug GRU seed 2"),
              ("protorom_raw/gru_all_cont_s0", "aug GRU seed 0, continued"),
              ("protorom_raw/gru_copy_s0", "copy GRU"),
              ("protorom_raw/transformer_all_s0", "aug Transformer"),
              ("protorom_raw/gru_b32_s0", "word-form GRU"),
              ("protorom/transformer_cont_s0", "Transformer 2-stage")]
for run, label in candidates:
    d, suf = best_of(run)
    if d:
        systems[label] = d
        sources[label] = suf
crf, _ = best_of("protorom_raw/classic", ("",)) if (RES / "protorom_raw/classic/predictions_test.jsonl").exists() else (None, None)
crf = crf or load(RES / "protorom_raw" / "classic" / "predictions_crf_test.jsonl")
systems["word-form CRF ensemble"] = crf
sources["word-form CRF ensemble"] = "(plain)"

names = list(systems)
ids = [i for i in crf if all(i in systems[n] for n in names)]
golds = [crf[i]["gold"] for i in ids]
res = {"sources": sources}
for n in names:
    res[n] = evaluate([systems[n][i]["pred"] for i in ids], golds)


def majority(subset, tie):
    out = []
    for i in ids:
        c = Counter("".join(systems[n][i]["pred"]) for n in subset)
        best, k = c.most_common(1)[0]
        out.append(list(best) if k > 1 else systems[tie][i]["pred"])
    return out


def oracle(subset):
    return [golds[k] if any(systems[n][i]["pred"] == golds[k] for n in subset) else systems[subset[0]][i]["pred"]
            for k, i in enumerate(ids)]


tie = "3-seed decoding ensemble" if "3-seed decoding ensemble" in names else names[0]
seeds = [n for n in names if n.startswith("aug GRU seed") and "continued" not in n]
if len(seeds) >= 2:
    res[f"majority of {len(seeds)} GRU seeds (tie: seed 0)"] = evaluate(majority(seeds, seeds[0]), golds)
res[f"majority of all {len(names)} systems (tie: {tie})"] = evaluate(majority(names, tie), golds)
strong = [n for n in names if n not in ("word-form GRU", "Transformer 2-stage", "word-form CRF ensemble")]
res[f"majority of {len(strong)} strongest systems (tie: {tie})"] = evaluate(majority(strong, tie), golds)
neural = [n for n in names if "CRF ensemble" not in n]
res[f"majority of {len(neural)} neural systems (tie: {tie})"] = evaluate(majority(neural, tie), golds)
res["oracle of all systems"] = evaluate(oracle(names), golds)
# predictions of the full majority vote, for the significance analysis and the error analysis
with open(RES / "protorom" / "ensemble3_majority_test.jsonl", "w", encoding="utf-8") as f:
    for i, p in zip(ids, majority(names, tie)):
        f.write(json.dumps({"id": i, "gold": crf[i]["gold"], "pred": p, "daughters": crf[i]["daughters"]},
                           ensure_ascii=False) + "\n")
for k, v in res.items():
    if k == "sources":
        continue
    print(f"{k:70s} acc {v['acc']:.2f} ped {v['ped']:.3f}   {sources.get(k, '')}")
(RES / "protorom" / "ensemble3.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
