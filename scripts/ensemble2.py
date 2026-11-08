"""Final ensembles of the second improvement round (ProtoRom test set).

Components (all with test-time augmentation + CRF-consistency re-ranking where available):
  * augmented GRU seeds 0, 1, 2
  * augmented Transformer on word forms (CRF re-ranked)
  * word-form CRF ensemble
Writes results/protorom/ensemble2.json.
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


def first(*paths):
    for p in paths:
        d = load(p)
        if d:
            return d, str(p)
    return None, None


systems = {}
for s in (0, 1, 2):
    d, src = first(RES / "protorom_raw" / f"gru_all_s{s}" / "predictions_test_tta_rerank_p2d.jsonl",
                   RES / "protorom_raw" / f"gru_all_s{s}" / "predictions_test_tta_rerank_crf.jsonl",
                   RES / "protorom_raw" / f"gru_all_s{s}" / "predictions_test_rerank_crf.jsonl")
    if d:
        systems[f"aug GRU seed {s} ({Path(src).name})"] = d
d, src = first(RES / "protorom_raw" / "transformer_all_s0" / "predictions_test_rerank_crf.jsonl")
if d:
    systems["aug Transformer (CRF re-ranked)"] = d
d, src = first(RES / "protorom_raw" / "gru_b32_s0" / "predictions_test_rerank_crf.jsonl")
if d:
    systems["word-form GRU (CRF re-ranked)"] = d
d, src = first(RES / "protorom" / "transformer_cont_s0" / "predictions_test_rerank_crf.jsonl")
if d:
    systems["Transformer 2-stage (CRF re-ranked)"] = d
crf, _ = first(RES / "protorom_raw" / "classic" / "predictions_crf_test.jsonl")
systems["word-form CRF ensemble"] = crf

names = list(systems)
ids = [i for i in crf if all(i in systems[n] for n in names)]
golds = [crf[i]["gold"] for i in ids]
res = {}
for n in names:
    res[n] = evaluate([systems[n][i]["pred"] for i in ids], golds)


def majority(subset, tie):
    out = []
    for i in ids:
        c = Counter("".join(systems[n][i]["pred"]) for n in subset)
        best, k = c.most_common(1)[0]
        out.append(list(best) if k > 1 else systems[tie][i]["pred"])
    return out


seeds = [n for n in names if n.startswith("aug GRU seed")]
if len(seeds) >= 2:
    res[f"majority of {len(seeds)} GRU seeds (tie: seed 0)"] = evaluate(majority(seeds, seeds[0]), golds)
all_sys = names
res[f"majority of all {len(all_sys)} systems (tie: seed 0)"] = evaluate(majority(all_sys, seeds[0] if seeds else names[0]), golds)
strong = [n for n in names if "word-form GRU" not in n and "2-stage" not in n]
res[f"majority of {len(strong)} strongest systems (tie: seed 0)"] = evaluate(majority(strong, seeds[0] if seeds else names[0]), golds)
res["oracle of all systems"] = evaluate([golds[k] if any(systems[n][i]["pred"] == golds[k] for n in names) else systems[names[0]][i]["pred"]
                                        for k, i in enumerate(ids)], golds)
for k, v in res.items():
    print(f"{k:70s} acc {v['acc']:.2f} ped {v['ped']:.3f}")
(RES / "protorom" / "ensemble2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
