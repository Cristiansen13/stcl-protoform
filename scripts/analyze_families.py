"""Aggregate the runs of scripts/run_families.py over the random re-splits: mean and standard deviation
of exact accuracy, PED, NED and B-cubed F-score per family and system, next to the published SVM and
CorPaR B-cubed scores of List, Forkel & Hill (2022) (their results/datasets-*.tsv, 100 splits).

    python scripts/analyze_families.py   -> results/families/summary.json, paper/tables/families.tex
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protorec.data import LISTREC  # noqa: E402

RES = ROOT / "results"
TAB = ROOT / "paper" / "tables"
LISTREC_DIR = ROOT / "external" / "listrec" / "supervised-reconstruction-paper" / "results"
LABEL = {"bai": "Bai", "burmish": "Burmish", "karen": "Karen", "lalo": "Lalo", "purus": "Purus"}

SYSTEMS = [  # (key, label, how to read the test metrics of one re-split)
    ("majority", "alignment majority", lambda d: _classic(d, "majority")),
    ("crf", "CRF ensemble", lambda d: _classic(d, "crf")),
    ("gru", "GRU (aug.)", lambda d: _json(d / "gru_s0" / "metrics.json", "test")),
    ("transformer", "Transformer (aug.)", lambda d: _json(d / "transformer_s0" / "metrics.json", "test")),
    ("gru_tta", "GRU + TTA", lambda d: _json(d / "gru_tta" / "metrics_tta.json", "test")),
    ("gru_tta_crf", "GRU + TTA + CRF re-ranking", lambda d: _json(d / "gru_tta" / "rerank_crf_tta.json", "test_reranked")),
    ("ens2", "GRU+Transformer ensemble + TTA", lambda d: _json(d / "ens2" / "metrics_tta.json", "test")),
    ("ens2_crf", "ensemble + TTA + CRF re-ranking", lambda d: _json(d / "ens2" / "rerank_crf_tta.json", "test_reranked")),
]


def _json(p: Path, key: str):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get(key)


def _classic(d: Path, name: str):
    m = _json(d / "classic" / "metrics.json", name)
    return m["test"] if m else None


def published():
    out = {}
    for clf in ("svm", "corpar"):
        p = LISTREC_DIR / f"datasets-{clf}.tsv"
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        head = lines[0].split("\t")
        for l in lines[1:]:
            cells = l.split("\t")
            out.setdefault(cells[0].lower(), {})[clf] = float(cells[head.index("PosStrIni")])
    return out


def main():
    pub = published()
    summary = {"published_bcubed": pub, "families": {}}
    rows = []
    for name in LISTREC:
        runs = sorted(RES.glob(f"{name}_r*"))
        fam = {"n_runs": len(runs), "systems": {}}
        for key, label, reader in SYSTEMS:
            ms = [m for m in (reader(d) for d in runs) if m]
            if not ms:
                continue
            agg = {}
            for metric in ("acc", "ped", "ned", "bcfs"):
                vals = [m[metric] for m in ms if metric in m]
                if vals:
                    agg[metric] = {"mean": st.mean(vals), "sd": st.pstdev(vals) if len(vals) > 1 else 0.0, "n": len(vals)}
            fam["systems"][key] = {"label": label, **agg}
        summary["families"][name] = fam
        print(f"{LABEL[name]} ({len(runs)} splits; published SVM B-cubed {pub.get(name, {}).get('svm', float('nan')):.3f}):")
        for key, s in fam["systems"].items():
            print(f"  {s['label']:34s} acc {s['acc']['mean']:5.1f}±{s['acc']['sd']:.1f}  ped {s['ped']['mean']:.3f}  "
                  f"ned {s['ned']['mean']:.3f}  bcfs {s['bcfs']['mean']:.3f}±{s['bcfs']['sd']:.3f}")
    (RES / "families").mkdir(exist_ok=True)
    (RES / "families" / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # LaTeX: one block per family, B-cubed F and accuracy of the main systems, published SVM / CorPaR
    keys = ["crf", "gru", "transformer", "gru_tta_crf", "ens2", "ens2_crf"]
    heads = ["CRF", "GRU", "Transf.", "GRU+TTA+CRF", "ens.+TTA", "ens.+TTA+CRF"]
    lines = [r"\begin{tabular}{l" + "c" * len(keys) + "cc}", r"\toprule",
             "family & " + " & ".join(heads) + r" & SVM & CorPaR \\", r"\midrule"]
    for name in LISTREC:
        fam = summary["families"][name]["systems"]
        b = [fam[k]["bcfs"]["mean"] if k in fam else float("nan") for k in keys]
        best = max(x for x in b if x == x) if any(x == x for x in b) else None
        cells = [(r"\textbf{%.3f}" % x if x == best else "%.3f" % x) if x == x else "--" for x in b]
        p = pub.get(name, {})
        lines.append(f"{LABEL[name]} (B$^3$F) & " + " & ".join(cells)
                     + f" & {p.get('svm', float('nan')):.3f} & {p.get('corpar', float('nan')):.3f} \\\\")
        accs = [fam[k]["acc"]["mean"] if k in fam else float("nan") for k in keys]
        lines.append(r"\quad accuracy (\%) & " + " & ".join(("%.1f" % x) if x == x else "--" for x in accs) + r" & -- & -- \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "families.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", TAB / "families.tex")


if __name__ == "__main__":
    main()
