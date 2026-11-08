"""Test-time augmentation for a reconstruction model trained with reflex shuffling: decode every
cognate set under K random reflex orders (plus the canonical order), then fuse the beams by summing
length-normalised log-probabilities over orders (a candidate absent from an order's beam gets that
order's worst score minus one).  Writes predictions_{split}_tta.jsonl and metrics_tta.json.

    python scripts/tta_decode.py --run results/protorom_raw/gru_all_s0 --dataset protorom_raw --orders 5
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.data import DATASETS, CognateSet, read_splits  # noqa: E402
from protorec.metrics import evaluate  # noqa: E402
from protorec.nn import beam_search, collate, encode_set  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from rerank_p2d import load_model  # noqa: E402


def decode_orders(model, vocab, langs, sets, n_orders, beam, seed):
    rng = random.Random(seed)
    per_set = []
    for s in sets:
        orders = [list(langs)]
        present = [l for l in langs if l in s.daughters]
        for _ in range(n_orders):
            o = present[:]
            rng.shuffle(o)
            orders.append(o)
        fused = defaultdict(float)
        seen_in = defaultdict(int)
        beams = []
        for order in orders:
            batch = collate([encode_set(s, vocab, order)], vocab.pad)
            hyps = beam_search(model, batch, beam=beam)
            # keyed by the token tuple (not the joined string): IPA tokens can span several characters
            hyps = [(tuple(vocab.decode(h)), sc / max(1, len(h) + 1)) for h, sc in hyps]
            beams.append(dict(hyps))
        union = set().union(*[b.keys() for b in beams])
        for b in beams:
            worst = min(b.values()) - 1.0 if b else -50.0
            for c in union:
                fused[c] += b.get(c, worst)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        per_set.append(ranked)
    return per_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--orders", type=int, default=5)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    phonetic = DATASETS[a.dataset]["phonetic"]
    model, vocab, langs = load_model(Path(a.run))
    splits = read_splits(a.dataset)
    results = {}
    for sp in ("dev", "test"):
        sets = splits[sp]
        ranked = decode_orders(model, vocab, langs, sets, a.orders, a.beam, a.seed)
        preds = [list(r[0][0]) if r else [] for r in ranked]
        cands = [[list(c) for c, _ in r[:10]] for r in ranked]
        results[sp] = evaluate(preds, [s.target for s in sets], phonetic, candidates=cands)
        print(sp, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[sp].items()}, flush=True)
        with open(Path(a.run) / f"predictions_{sp}_tta.jsonl", "w", encoding="utf-8") as f:
            for s, r in zip(sets, ranked):
                f.write(json.dumps({"id": s.id, "gold": s.target, "pred": list(r[0][0]) if r else [],
                                    "cands": [list(c) for c, _ in r[:10]], "scores": [sc for _, sc in r[:10]],
                                    "daughters": s.daughters}, ensure_ascii=False) + "\n")
    (Path(a.run) / "metrics_tta.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
