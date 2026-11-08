"""Corpus-level sound / spelling correspondences between every daughter language
and the proto-language, extracted from Needleman–Wunsch alignments of the
training data.  Produces

* paper/tables/correspondences_<dataset>.tex – the most frequent non-identity
  correspondences per language (proto token -> daughter token),
* paper/tables/ambiguity.tex – for every language the conditional entropy
  H(proto | daughter token) in bits: how ambiguous is reconstruction from that
  language alone?  (a model-free predictor of the leave-one-language-out
  ablation).

    python scripts/correspondences.py
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TAB = ROOT / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

from protorec.align import GAP, nw_align  # noqa: E402
from protorec.data import DATASETS, read_split  # noqa: E402

LABEL = {"protorom": "ProtoRom", "wikihan": "WikiHan", "romphon": "Rom-phon"}


def analyse(name: str, top: int = 8):
    langs = DATASETS[name]["langs"]
    train = read_split(name, "train")
    pair_counts = {l: Counter() for l in langs}
    d_counts = {l: Counter() for l in langs}
    for s in train:
        for l, d in s.daughters.items():
            da, pa, _ = nw_align(d, s.target)
            for x, y in zip(da, pa):
                pair_counts[l][(y, x)] += 1      # (proto, daughter)
                d_counts[l][x] += 1
    rows_corr, rows_amb = [], []
    for l in langs:
        pc, dc = pair_counts[l], d_counts[l]
        total = sum(pc.values())
        ident = sum(c for (y, x), c in pc.items() if y == x)
        # conditional entropy H(proto | daughter token), weighted by daughter token frequency
        H = 0.0
        for x, nx in dc.items():
            px = nx / total
            hx = 0.0
            for (y, xx), c in pc.items():
                if xx == x:
                    p = c / nx
                    hx -= p * math.log2(p)
            H += px * hx
        rows_amb.append((l, total, 100 * ident / total, H))
        non_id = [((y, x), c) for (y, x), c in pc.most_common() if y != x][:top]
        txt = ", ".join(f"{(y if y != GAP else '$\\varnothing$')}→{(x if x != GAP else '$\\varnothing$')} ({c})"
                        for (y, x), c in non_id)
        rows_corr.append((l, txt))
    with open(TAB / f"correspondences_{name}.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{lp{0.82\\linewidth}}\n\\toprule\nLanguage & most frequent non-identity correspondences (proto→reflex, count) \\\\\n\\midrule\n")
        for l, txt in rows_corr:
            f.write(f"{l} & {txt} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return rows_amb


def main():
    amb = {}
    for name in ["protorom", "romphon", "wikihan"]:
        try:
            amb[name] = analyse(name)
        except FileNotFoundError:
            continue
        print(name, [(l, round(h, 2)) for l, _, _, h in amb[name]])
    with open(TAB / "ambiguity.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{llrrr}\n\\toprule\nDataset & Language & tokens & ident.\\,\\% & $H$ (bits) \\\\\n\\midrule\n")
        for name, rows in amb.items():
            for l, total, ident, H in rows:
                f.write(f"{LABEL[name]} & {l} & {total:,} & {ident:.1f} & {H:.2f} \\\\\n")
            f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
