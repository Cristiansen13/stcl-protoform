"""Build the random re-splits of the List, Forkel & Hill (2022) datasets (Bai, Burmish, Karen, Lalo,
Purus): data/<name>_r<k>/{train,dev,test}.jsonl for k < --runs, 80/10/10 by cognate set.

    python scripts/prepare_families.py --runs 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.data import DATA, LISTREC, load_listrec, split_random, write_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--datasets", default=",".join(LISTREC))
    a = ap.parse_args()
    stats = {}
    for name in a.datasets.split(","):
        sets = load_listrec(name)
        langs = sorted({l for s in sets for l in s.daughters})
        words = sum(len(s.daughters) for s in sets)
        proto_vocab = sorted({t for s in sets for t in s.target})
        stats[name] = {"proto": LISTREC[name][1], "n_sets": len(sets), "n_words": words, "n_langs": len(langs),
                       "langs": langs, "proto_vocab": len(proto_vocab),
                       "mean_reflexes": round(words / len(sets), 2),
                       "mean_proto_len": round(sum(len(s.target) for s in sets) / len(sets), 2)}
        for r in range(a.runs):
            splits = split_random(sets, seed=r)
            write_splits(splits, f"{name}_r{r}")
        print(f"{name:8s} {LISTREC[name][1]:13s} sets {len(sets):5d} words {words:5d} langs {len(langs):2d} "
              f"proto vocab {len(proto_vocab):3d} -> {a.runs} splits of "
              f"{len(splits['train'])}/{len(splits['dev'])}/{len(splits['test'])}", flush=True)
    (DATA / "families_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
