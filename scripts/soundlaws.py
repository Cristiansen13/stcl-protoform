"""Mine the sound-correspondence rule book of a dataset (protorec.soundlaws.RuleBook) from the training
alignments, measure how regular the test reflexes are under it, print the rules of every language,
and link the errors of the final system to irregular correspondences.

    python scripts/soundlaws.py --dataset protorom_raw --final results/protorom_raw/gru_tr_ens4/predictions_test_tta_rerank_lex.jsonl
    python scripts/soundlaws.py --dataset wikihan --final results/wikihan/ens4/predictions_test_tta.jsonl

Writes results/<dataset>/soundlaws.json (the rule book, loaded by the web demo), soundlaws_analysis.json,
soundlaws.md (readable report) and paper/tables/soundlaws_<dataset>.tex.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.data import DATASETS, read_split  # noqa: E402
from protorec.soundlaws import NONE, RuleBook, format_ctx  # noqa: E402

TAB = ROOT / "paper" / "tables"


def esc(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("#", r"\#").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("|", r"$|$"))


def show(o: str, phonetic: bool) -> str:
    return o if phonetic or o == NONE else o.replace(" ", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--final", default=None, help="predictions_test*.jsonl of the final system (error linkage)")
    ap.add_argument("--min_count", type=int, default=5)
    ap.add_argument("--top", type=int, default=6, help="rules per language in the LaTeX table")
    a = ap.parse_args()
    info = DATASETS[a.dataset]
    phonetic = info["phonetic"]
    train, test = read_split(a.dataset, "train"), read_split(a.dataset, "test")
    langs = info["langs"]
    rb = RuleBook(langs, min_count=a.min_count).fit(train)
    out_dir = ROOT / "results" / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    rb.save(out_dir / "soundlaws.json")

    # 1. regularity of the test reflexes with respect to the gold proto-forms
    analysis = {"dataset": a.dataset, "min_count": a.min_count, "languages": {}}
    for l in langs:
        n = hit = hit0 = irregular = unseen = 0
        for s in test:
            if l not in s.daughters or not s.daughters[l]:
                continue
            for r in rb.explain(l, s.daughters[l], s.target):
                n += 1
                hit += r["outcome"] == r["expected"]
                dist0 = rb.counts[l].get(r["proto"], {}).get("", {}).get("", Counter())
                hit0 += bool(dist0) and dist0.most_common(1)[0][0] == r["outcome"]
                irregular += not r["regular"]
                unseen += r["level"] == "unseen"
        analysis["languages"][l] = {"n_correspondences_test": n, "rulebook_acc": round(100 * hit / max(1, n), 2),
                                    "unconditioned_acc": round(100 * hit0 / max(1, n), 2),
                                    "irregular_pct": round(100 * irregular / max(1, n), 2),
                                    "unseen_proto_tokens": unseen, "n_train_units": rb.n_units[l]}
    # 2. the rules
    rules = {l: rb.rules(l) for l in langs}
    analysis["n_rules"] = {l: {"proto_tokens": len(rules[l]), "conditioned": sum(len(r["conditioned"]) for r in rules[l])}
                           for l in langs}

    # 3. error linkage with the final system
    if a.final and Path(a.final).exists():
        rows = [json.loads(x) for x in open(a.final, encoding="utf-8")]
        by_irr = defaultdict(lambda: [0, 0])
        regs = {"correct": [], "wrong": []}
        over = total_err = 0
        examples = []
        for r in rows:
            irr = 0
            reg_gold = reg_pred = 0.0
            for l, d in r["daughters"].items():
                if l in rb.counts and d:
                    irr += sum(not x["regular"] for x in rb.explain(l, d, r["gold"]))
                    reg_gold += rb.regularity(l, d, r["gold"])
                    reg_pred += rb.regularity(l, d, r["pred"]) if r["pred"] else -7.0
            ok = r["pred"] == r["gold"]
            key = "0" if irr == 0 else ("1" if irr == 1 else "2+")
            by_irr[key][0] += ok
            by_irr[key][1] += 1
            regs["correct" if ok else "wrong"].append(irr)
            if not ok:
                total_err += 1
                if reg_pred > reg_gold:
                    over += 1
                    if len(examples) < 25:
                        examples.append({"gold": "".join(r["gold"]) if not phonetic else " ".join(r["gold"]),
                                         "pred": "".join(r["pred"]) if not phonetic else " ".join(r["pred"]),
                                         "reg_gold": round(reg_gold, 2), "reg_pred": round(reg_pred, 2)})
        analysis["final_system"] = {
            "file": a.final, "n": len(rows),
            "acc_by_irregular_correspondences": {k: {"n": v[1], "acc": round(100 * v[0] / v[1], 2)} for k, v in sorted(by_irr.items())},
            "mean_irregular_correct": round(sum(regs["correct"]) / max(1, len(regs["correct"])), 3),
            "mean_irregular_wrong": round(sum(regs["wrong"]) / max(1, len(regs["wrong"])), 3),
            "errors_more_regular_than_gold_pct": round(100 * over / max(1, total_err), 2),
            "examples_over_regularisation": examples,
        }
    (out_dir / "soundlaws_analysis.json").write_text(json.dumps(analysis, indent=1, ensure_ascii=False), encoding="utf-8")

    # 4. readable report
    md = [f"# Sound-correspondence rule book: {a.dataset}", "",
          f"Mined from {len(train)} training cognate sets; contexts with fewer than {a.min_count} occurrences back off "
          "to the next more general level (left|right token > left > right > classes > none).", "",
          "| language | correspondences (test) | rule-book accuracy | unconditioned accuracy | irregular (p < 0.1) |",
          "|---|---|---|---|---|"]
    for l, v in analysis["languages"].items():
        md.append(f"| {l} | {v['n_correspondences_test']} | {v['rulebook_acc']:.1f}% | {v['unconditioned_acc']:.1f}% | {v['irregular_pct']:.1f}% |")
    if "final_system" in analysis:
        f = analysis["final_system"]
        md += ["", f"Final system ({f['file']}): accuracy by number of irregular correspondences in the set: "
               + ", ".join(f"{k}: {v['acc']:.1f}% (n={v['n']})" for k, v in f["acc_by_irregular_correspondences"].items())
               + f"; mean irregular correspondences in correct sets {f['mean_irregular_correct']}, in wrong sets "
               f"{f['mean_irregular_wrong']}; {f['errors_more_regular_than_gold_pct']:.1f}% of the errors are more regular "
               "than the gold form under the rule book (over-regularisation)."]
    for l in langs:
        md += ["", f"## {l}", "", "| proto | n | default outcome | conditioned outcomes (context: outcome, reliability, n) |", "|---|---|---|---|"]
        for r in rules[l][:40]:
            cond = "; ".join(f"{format_ctx(c['level'], c['context'])}: {show(c['outcome'], phonetic)} ({c['p']:.2f}, {c['n']})"
                             for c in r["conditioned"][:6])
            md.append(f"| {r['proto']} | {r['n']} | {show(r['default'], phonetic)} ({r['p_default']:.2f}) | {cond} |")
    (out_dir / "soundlaws.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 5. LaTeX table: the largest conditioned rules of every language
    lines = [r"\begin{tabular}{llrl}", r"\toprule", r"language & rule & $n$ & reliability \\", r"\midrule"]
    for l in langs:
        cands = []
        for r in rules[l]:
            for c in r["conditioned"]:
                cands.append((c["n"], r["proto"], c, r))
        cands.sort(key=lambda x: -x[0])
        first = True
        for n, y, c, r in cands[:a.top]:
            ctx = format_ctx(c["level"], c["context"])
            lines.append(f"{esc(l) if first else ''} & {esc(y)} $\\rightarrow$ {esc(show(c['outcome'], phonetic))} / {esc(ctx)}"
                         f" (default {esc(show(r['default'], phonetic))}) & {n} & {c['p']:.2f} \\\\")
            first = False
    lines += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"soundlaws_{a.dataset}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for l, v in analysis["languages"].items():
        print(f"{l:10s} test correspondences {v['n_correspondences_test']:6d}  rule-book acc {v['rulebook_acc']:5.1f}  "
              f"unconditioned {v['unconditioned_acc']:5.1f}  irregular {v['irregular_pct']:4.1f}%  rules {analysis['n_rules'][l]}")
    if "final_system" in analysis:
        print(json.dumps({k: v for k, v in analysis["final_system"].items() if k != "examples_over_regularisation"}, indent=1))
        for e in analysis["final_system"]["examples_over_regularisation"][:8]:
            print("  over-regularised:", e)


if __name__ == "__main__":
    main()
