"""Round 13 against round 12 on the five List families (test, means over the 5 re-splits).

    python scripts/analyze_round13.py [--tags r13_words,r13_bcubed] [--out results/round13_summary.json]

Per family: the round-12 chain (sca_word_sca.json: SCA inside the chain, iteration by dev words), each
round-13 run (chain B3F and words right, the gold-set words as the ceiling), and the six first-stage
variants of round 13 (test B3F, words at the chosen threshold, words at the B3F threshold, how often each
variant was chosen). Prints markdown tables; writes the numbers as JSON.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ["purus", "karen", "bai", "lalo", "burmish"]
R12 = "sca_word_sca"
VARIANTS = ["all", "sca", "slot_surface", "slot_nocrf", "slot", "slot_is"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 1) if xs else None


def chain(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    rs = list(d["resplits"].values())
    out = {"n": len(rs),
           "it0_b3f": mean([r["test"][0]["bcubed_f"] for r in rs]),
           "b3f": mean([r["test_final"]["bcubed_f"] for r in rs]),
           "words": mean([r["test_final"].get("word_acc") for r in rs]),
           "words_it0": mean([r["test"][0].get("word_acc") for r in rs]),
           "gold_words": mean([r["gold"]["test"]["word_acc"] for r in rs]),
           "best_iter": Counter(r["best_iter"] for r in rs)}
    chosen = Counter()
    var = {}
    for v in VARIANTS:
        rows = [r["stage1"][v] for r in rs if isinstance(r.get("stage1", {}).get(v), dict)]
        if not rows:
            continue
        var[v] = {"b3f": mean([x["test"]["f"] for x in rows]),
                  "words": mean([x["test"].get("word_acc") for x in rows]),
                  # stored only where the words objective moved the threshold; elsewhere the two are the same
                  "words_at_b3f_thr": mean([x["test"].get("word_acc_at_bcubed_threshold", x["test"].get("word_acc"))
                                            for x in rows]),
                  "dev_words": mean([x["dev"].get("word_acc") for x in rows])}
    for r in rs:
        if r.get("stage1", {}).get("chosen"):
            chosen[r["stage1"]["chosen"]] += 1
    out["variants"] = var
    out["chosen"] = dict(chosen)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="r13_words,r13_bcubed")
    ap.add_argument("--out", default="results/round13_summary.json")
    ap.add_argument("--tex", action="store_true", help="also write paper/tables/slot_word.tex")
    a = ap.parse_args()
    tags = a.tags.split(",")
    summary = {}
    print("| family | round 12 B3F / words | " + " | ".join(f"{t} B3F / words" for t in tags) + " | gold-set words |")
    print("|---|---|" + "---|" * len(tags) + "---|")
    for f in FAMILIES:
        base = ROOT / "results" / "families_iter" / f
        row = {"r12": chain(base / f"{R12}.json")}
        for t in tags:
            row[t] = chain(base / f"{t}.json")
        summary[f] = row
        cell = lambda c: "n/a" if c is None else f"{c['b3f']} / {c['words']}"
        gold = next((c["gold_words"] for c in row.values() if c), None)
        print(f"| {f} | {cell(row['r12'])} | " + " | ".join(cell(row[t]) for t in tags) + f" | {gold} |")
    for t in tags:
        print(f"\nFirst stages, {t} (test B3F / words at the chosen threshold / words at the B3F threshold; times chosen)")
        print("| family | " + " | ".join(VARIANTS) + " |")
        print("|---|" + "---|" * len(VARIANTS))
        for f in FAMILIES:
            c = summary[f][t]
            if c is None:
                print(f"| {f} | " + " | ".join("n/a" for _ in VARIANTS) + " |")
                continue
            cells = []
            for v in VARIANTS:
                x = c["variants"].get(v)
                cells.append("n/a" if x is None else
                             f"{x['b3f']} / {x['words']} / {x['words_at_b3f_thr']}"
                             + (f" ({c['chosen'][v]}x)" if c["chosen"].get(v) else ""))
            print(f"| {f} | " + " | ".join(cells) + " |")
    out = ROOT / a.out
    out.write_text(json.dumps(summary, indent=1, default=dict), encoding="utf-8")
    print("\nwrote", out.relative_to(ROOT))
    if a.tex:
        write_tex()


LABEL = {"all": "+ CRF (round 8)", "sca": "SCA distance alone (round 12)", "slot_surface": "slot-trained, surface",
         "slot_nocrf": "slot-trained, + PMI", "slot": "slot-trained, + PMI + CRF + distances",
         "slot_is": "\\quad same, in-sample CRF / PMI"}


def write_tex(path: str = "paper/tables/slot_word.tex"):
    """paper/tables/slot_word.tex: the round-13 first stages (from r13_bcubed: B3F thresholds) and the chains of
    rounds 8, 12 and 13 (B3F, words right), the gold-set words as the ceiling."""
    fam = [(f, f.capitalize()) for f in FAMILIES]
    base = lambda f: ROOT / "results" / "families_iter" / f
    C = {t: {f: chain(base(f) / f"{t}.json") for f, _ in fam}
         for t in ("con_all", R12, "r13_bcubed", "r13_words", "r13_fixed_slot", "r13_fixed_slot_is")}
    S = C["r13_bcubed"]
    cell = lambda x: "--" if x is None else f"{x:.1f}"
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule", r"measure & system & Purus & Karen & Bai & Lalo & Burmish \\", r"\midrule"]

    def row(m, s, fn):
        L.append(f"{m} & {s} & " + " & ".join(fn(f) for f, _ in fam) + r" \\")
    for key, m in (("b3f", r"first stage, B$^3$F"), ("words", "first stage, words right")):
        for i, v in enumerate(VARIANTS):
            row(m if i == 0 else "", LABEL[v], lambda f, v=v, key=key: cell((S[f] or {}).get("variants", {}).get(v, {}).get(key)))
        L.append(r"\midrule")
    L.append(r"\multicolumn{2}{l}{chosen on dev (re-splits)} & " + " & ".join(
        r"\multicolumn{1}{l}{" + (", ".join(f"{k} ({n})" for k, n in sorted((S[f] or {}).get("chosen", {}).items(), key=lambda x: -x[1]) if n)
                                  .replace("_", r"\_") or "--") + "}" for f, _ in fam) + r" \\")
    L.append(r"\midrule")
    chains = [("con_all", "round 8"), (R12, "round 12 (SCA first stage)"), ("r13_bcubed", "round 13, first stage chosen on dev"),
              ("r13_words", "round 13, chosen by dev words right"), ("r13_fixed_slot", "round 13, slot-trained first stage"),
              ("r13_fixed_slot_is", r"\quad same, in-sample CRF / PMI")]
    for key, m in (("b3f", r"chain, B$^3$F"), ("words", "chain, words right")):
        for i, (t, s) in enumerate(chains):
            if any(C[t].values()):
                row(m if i == 0 else "", s, lambda f, t=t, key=key: cell((C[t][f] or {}).get(key)))
        L.append(r"\midrule")
    row("", "gold sets, words right", lambda f: cell(next((c[f]["gold_words"] for c in C.values() if c[f]), None)))
    L += [r"\bottomrule", r"\end{tabular}"]
    p = ROOT / path
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
