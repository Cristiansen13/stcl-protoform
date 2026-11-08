"""Decoding-time ensemble of several trained models that share a vocabulary (e.g. the seeds of one
configuration): beam search over the step-wise average of the members' log-probabilities (or
probabilities), optionally with test-time augmentation over reflex orders (as in tta_decode.py).

    python scripts/ensemble_decode.py --runs results/protorom_raw/gru_all_s0,results/protorom_raw/gru_all_s1,results/protorom_raw/gru_all_s2 \
        --out results/protorom_raw/gru_all_ens --dataset protorom_raw --orders 5

With --orders 0 only the canonical reflex order is decoded (predictions_{split}.jsonl, metrics.json);
with --orders K > 0 the K random orders are added and the beams fused (predictions_{split}_tta.jsonl,
metrics_tta.json), so that the ensemble and the test-time augmentation can be assessed separately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from protorec.data import DATASETS, read_splits  # noqa: E402
from protorec.metrics import evaluate  # noqa: E402
from protorec.nn import EnsembleModel  # noqa: E402
from rerank_p2d import load_model  # noqa: E402
from tta_decode import decode_orders  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run directories (members)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--orders", type=int, default=0, help="random reflex orders for test-time augmentation")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--mode", default="logprob", choices=["logprob", "prob"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", default="dev,test")
    a = ap.parse_args()
    phonetic = DATASETS[a.dataset]["phonetic"]
    members = []
    for r in a.runs.split(","):
        model, vocab, langs = load_model(Path(r))
        members.append(model)
    ens = EnsembleModel(members, mode=a.mode)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"model": "ensemble", "members": a.runs.split(","), "mode": a.mode,
                                                 "orders": a.orders, "beam": a.beam, "langs": langs}, indent=1),
                                     encoding="utf-8")
    tag = "_tta" if a.orders > 0 else ""
    splits = read_splits(a.dataset)
    results = {"members": a.runs.split(","), "mode": a.mode, "orders": a.orders}
    for sp in a.splits.split(","):
        sets = splits[sp]
        t0 = time.time()
        ranked = decode_orders(ens, vocab, langs, sets, a.orders, a.beam, a.seed)
        preds = [list(r[0][0]) if r else [] for r in ranked]
        cands = [[list(c) for c, _ in r[:10]] for r in ranked]
        results[sp] = evaluate(preds, [s.target for s in sets], phonetic, candidates=cands)
        results[sp]["decode_seconds"] = time.time() - t0
        print(sp, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[sp].items()}, flush=True)
        with open(out / f"predictions_{sp}{tag}.jsonl", "w", encoding="utf-8") as f:
            for s, r in zip(sets, ranked):
                f.write(json.dumps({"id": s.id, "gold": s.target, "pred": list(r[0][0]) if r else [],
                                    "cands": [list(c) for c, _ in r[:10]], "scores": [sc for _, sc in r[:10]],
                                    "daughters": s.daughters}, ensure_ascii=False) + "\n")
    (out / f"metrics{tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
