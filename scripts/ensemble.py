"""Post-hoc ensembles of trained systems from their prediction files (ProtoRom by default).

* majority vote over the top-1 predictions of several runs (tie -> first run)
* n-best score fusion: sum of length-normalised log-probabilities of a candidate over runs
  (a candidate absent from a run's list gets that run's worst score minus 1)
* optional agreement with the CRF ensemble

    python scripts/ensemble.py --runs results/protorom_raw/gru_all_s0,results/protorom_raw/gru_all_s1,... \
        --crf results/protorom/classic/predictions_crf_test.jsonl --out results/protorom/ensemble.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protorec.metrics import evaluate  # noqa: E402


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["id"]] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run directories (predictions_test.jsonl inside)")
    ap.add_argument("--crf", default=None, help="CRF predictions_test.jsonl for agreement-based combination")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/protorom/ensemble.json")
    a = ap.parse_args()
    runs = [load(Path(r) / f"predictions_{a.split}.jsonl") for r in a.runs.split(",")]
    ids = [i for i in runs[0] if all(i in r for r in runs)]
    golds = [runs[0][i]["gold"] for i in ids]
    results = {}
    for k, r in enumerate(runs):
        results[f"run {k}: {a.runs.split(',')[k].split('/')[-1]}"] = evaluate([r[i]["pred"] for i in ids], golds)
    # majority vote
    votes = []
    for i in ids:
        c = Counter("".join(r[i]["pred"]) for r in runs)
        best, n = c.most_common(1)[0]
        votes.append(list(best) if n > 1 else runs[0][i]["pred"])
    results[f"majority vote of {len(runs)} runs"] = evaluate(votes, golds)
    # score fusion
    fused = []
    for i in ids:
        tot = defaultdict(float)
        for r in runs:
            cands = ["".join(c) for c in r[i]["cands"]]
            scores = r[i]["scores"]
            worst = min(scores) - 1.0 if scores else -50.0
            seen = {}
            for c, s in zip(cands, scores):
                seen[c] = s / max(1, len(c))  # length-normalised log-probability
            union = set(seen)
            for c in union:
                tot[c] += seen[c]
            # candidates proposed by other runs but not this one get the worst score
            for c in tot:
                if c not in seen:
                    tot[c] += worst / max(1, len(c))
        best = max(tot.items(), key=lambda kv: kv[1])[0]
        fused.append(list(best))
    results[f"n-best score fusion of {len(runs)} runs"] = evaluate(fused, golds)
    if a.crf:
        crf = load(a.crf)
        comb = []
        for i, v in zip(ids, votes):
            comb.append(v if "".join(v) in {"".join(c) for c in crf[i]["cands"]} else crf[i]["pred"])
        results["majority vote if in CRF candidates, else CRF"] = evaluate(comb, golds)
        comb2 = []
        for i, v in zip(ids, fused):
            comb2.append(v if "".join(v) in {"".join(c) for c in crf[i]["cands"]} else crf[i]["pred"])
        results["score fusion if in CRF candidates, else CRF"] = evaluate(comb2, golds)
    for k, v in results.items():
        print(f"{k:55s} acc {v['acc']:.2f} ped {v['ped']:.3f}")
    Path(a.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
