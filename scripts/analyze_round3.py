"""Analysis of the third improvement round on ProtoRom: what the lexicon term fixes and breaks, lenient
accuracies of the new pipelines, and what is left (gold outside the n-best, gold outside the lexicon,
citation-convention differences).  Writes results/protorom/round3_analysis.json.

    python scripts/analyze_round3.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import lenient  # noqa: E402

RES = ROOT / "results"
RAW = RES / "protorom_raw"


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


def acc(rows):
    return 100 * sum(r["pred"] == r["gold"] for r in rows) / len(rows)


def lenient_acc(rows):
    return 100 * sum(lenient("".join(r["pred"])) == lenient("".join(r["gold"])) for r in rows) / len(rows)


def convention_only(pred, gold):
    """Prediction and gold differ only by the citation convention (e.g. oculu/oculus/oculum, flore/florem)."""
    return pred != gold and lenient("".join(pred)) == lenient("".join(gold))


lex = set(json.loads((ROOT / "data" / "latin_lexicon.json").read_text(encoding="utf-8"))["forms"])
out = {}

# 1. what the lexicon term does to the CRF-re-ranked TTA beams of every model
for run in ("gru_all_s0", "gru_all_s1", "gru_all_s2", "gru_all_ens", "gru_tr_ens4", "ens5", "gru_copy_s0", "gru_all_cont_s0", "gru_all_ens4"):
    crf_rows = load(RAW / run / "predictions_test_tta_rerank_crf.jsonl")
    lex_rows = load(RAW / run / "predictions_test_tta_rerank_lex.jsonl")
    if not lex_rows:
        continue
    d = {"n": len(lex_rows), "acc_lex": acc(list(lex_rows.values())), "lenient_lex": lenient_acc(list(lex_rows.values()))}
    if crf_rows:
        fixed = sum(1 for i, r in lex_rows.items() if r["pred"] == r["gold"] and crf_rows[i]["pred"] != r["gold"])
        broken = sum(1 for i, r in lex_rows.items() if r["pred"] != r["gold"] and crf_rows[i]["pred"] == r["gold"])
        d.update({"acc_crf": acc(list(crf_rows.values())), "lenient_crf": lenient_acc(list(crf_rows.values())),
                  "fixed_by_lexicon": fixed, "broken_by_lexicon": broken})
        # which errors remain after the lexicon step
        err = [r for r in lex_rows.values() if r["pred"] != r["gold"]]
        in_nbest = [r for r in err if any(c == r["gold"] for c in r["cands"])]
        d["remaining_errors"] = {
            "n": len(err),
            "gold_not_in_nbest": len(err) - len(in_nbest),
            "gold_in_nbest_not_in_lexicon": sum("".join(r["gold"]) not in lex for r in in_nbest),
            "gold_in_nbest_in_lexicon_pred_in_lexicon": sum("".join(r["gold"]) in lex and "".join(r["pred"]) in lex for r in in_nbest),
            "gold_in_nbest_in_lexicon_pred_not": sum("".join(r["gold"]) in lex and "".join(r["pred"]) not in lex for r in in_nbest),
            "convention_only": sum(convention_only(r["pred"], r["gold"]) for r in err),
            "pred_in_lexicon": sum("".join(r["pred"]) in lex for r in err),
        }
        # the most frequent gold endings among the remaining errors vs. the predicted endings
        d["remaining_error_examples"] = [("".join(r["gold"]), "".join(r["pred"])) for r in err[:40]]
    out[run] = d

# 2. accuracy by number of reflexes for the best single pipeline and the base model
for run in ("gru_all_s0", "gru_all_ens"):
    base = load(RAW / run / "predictions_test.jsonl")
    best = load(RAW / run / "predictions_test_tta_rerank_lex.jsonl")
    if base and best:
        by_n = {}
        for n in (2, 3, 4, 5):
            ids = [i for i, r in base.items() if len(r["daughters"]) == n]
            if ids:
                by_n[n] = {"n": len(ids), "base": acc([base[i] for i in ids]), "final": acc([best[i] for i in ids])}
        out[f"{run}_by_n_reflexes"] = by_n

# 3. majority vote of round 3
maj = load(RES / "protorom" / "ensemble3_majority_test.jsonl")
if maj:
    rows = list(maj.values())
    out["majority"] = {"acc": acc(rows), "lenient": lenient_acc(rows),
                       "convention_only_errors": sum(convention_only(r["pred"], r["gold"]) for r in rows if r["pred"] != r["gold"])}

(RES / "protorom" / "round3_analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for k, v in out.items():
    if isinstance(v, dict) and "acc_lex" in v:
        print(f"{k:16s} CRF {v.get('acc_crf', float('nan')):.2f} -> lex {v['acc_lex']:.2f} (lenient {v.get('lenient_crf', float('nan')):.1f} -> {v['lenient_lex']:.1f}); "
              f"fixed {v.get('fixed_by_lexicon')} broken {v.get('broken_by_lexicon')}; remaining {v.get('remaining_errors')}")
    else:
        print(k, v)
