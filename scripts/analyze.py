"""Collect all results and produce the figures and LaTeX tables used in the paper.

    python scripts/analyze.py            # writes paper/figures/*.pdf and paper/tables/*.tex

The script is robust to missing experiments (tables simply omit them).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

from protorec.data import DATASETS, read_splits  # noqa: E402
from protorec.metrics import edit_ops, evaluate  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]

DATASET_LABEL = {"protorom": "ProtoRom", "protorom_all5": "ProtoRom-all5", "protorom_raw": "ProtoRom (raw forms)",
                 "protorom_nodia": "ProtoRom (no diacritics)", "protorom_all5_raw": "ProtoRom-all5 (raw forms)",
                 "protorom_all5_nodia": "ProtoRom-all5 (no diacritics)", "romphon": "Rom-phon (public)",
                 "romorth": "Rom-orth (public)", "wikihan": "WikiHan", "wikihan_own": "WikiHan (own split)",
                 "hou": "H\\'ou"}
SYSTEM_LABEL = {"copy_IT": "Copy Italian", "copy_Hakka": "Copy Hakka", "copy_Italian": "Copy Italian",
                "majority": "MSA majority", "knn": "$k$-NN", "logreg": "LogReg ensemble", "crf": "CRF ensemble",
                "gru": "GRU seq2seq", "transformer": "Transformer", "gru_phon": "GRU + PanPhon",
                "transformer_phon": "Transformer + PanPhon",
                "transformer_cont": "Transformer, 2nd stage (continued training)",
                "transformer_12ep": "Transformer, 12 epochs (reference for variants)"}


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_dir(ds: str, system: str, seed: int = 0) -> Path:
    """Directory of a system's run; for the Transformer the continued (two-stage) run is used
    when it exists, since it is the final model under our budget."""
    if system == "transformer":
        cont = RES / ds / f"transformer_cont_s{seed}"
        if (cont / "metrics.json").exists():
            return cont
    return RES / ds / f"{system}_s{seed}"


def fmt(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- #
# Dataset statistics
# --------------------------------------------------------------------------- #
def dataset_figures(stats):
    # coverage + conservativeness for ProtoRom and WikiHan
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    pr = stats["protorom"]["all"]
    langs = list(pr["coverage"])
    ax = axes[0]
    ax.bar(langs, [100 * pr["coverage"][l] / pr["n_sets"] for l in langs], color=PALETTE[0])
    ax.set_ylabel("sets with a reflex (%)")
    ax.set_title("ProtoRom: reflex coverage")
    ax = axes[1]
    n = pr["sets_by_n_daughters"]
    ax.bar([str(k) for k in n], [100 * v / pr["n_sets"] for v in n.values()], color=PALETTE[1])
    ax.set_xlabel("reflexes per cognate set")
    ax.set_ylabel("sets (%)")
    ax.set_title("ProtoRom: set size")
    ax = axes[2]
    wh = stats["wikihan"]["all"]
    wl = list(wh["coverage"])
    ax.bar(wl, [100 * wh["coverage"][l] / wh["n_sets"] for l in wl], color=PALETTE[2])
    ax.set_title("WikiHan: reflex coverage")
    ax.tick_params(axis="x", rotation=45)
    fig.savefig(FIG / "data_coverage.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, name, col in zip(axes, ["protorom", "wikihan"], PALETTE):
        d = stats[name]["all"]
        langs = list(d["daughter_ned_to_target"])
        vals = [d["daughter_ned_to_target"][l] for l in langs]
        order = np.argsort(vals)
        ax.barh([langs[i] for i in order], [vals[i] for i in order], color=col)
        ax.set_xlabel("normalised edit distance to proto-form")
        ax.set_title(DATASET_LABEL[name])
        for i, j in enumerate(order):
            ident = d["daughter_identical_pct"][langs[j]]
            ax.text(vals[j] + 0.01, i, f"{ident:.0f}% identical", va="center", fontsize=7)
        ax.set_xlim(0, max(vals) * 1.45)
    fig.savefig(FIG / "data_conservativeness.pdf")
    plt.close(fig)


def dataset_table(stats):
    rows = []
    for name in ["protorom", "protorom_all5", "romphon", "romorth", "wikihan", "hou"]:
        if name not in stats:
            continue
        d = stats[name]
        tr, dv, te = d["train"]["n_sets"], d["dev"]["n_sets"], d["test"]["n_sets"]
        a = d["all"]
        mean_refl = sum(int(k) * v for k, v in a["sets_by_n_daughters"].items()) / a["n_sets"]
        rows.append(f"{DATASET_LABEL[name]} & {len(a['coverage'])} & {tr:,} & {dv:,} & {te:,} & "
                    f"{a['target_len_mean']:.1f} & {a['n_target_types']} & {mean_refl:.1f} \\\\")
    body = "\n".join(rows)
    (TAB / "datasets.tex").write_text(
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\nDataset & Lang. & Train & Dev & Test & $|$proto$|$ & Types & Reflexes/set \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Collect results
# --------------------------------------------------------------------------- #
def collect():
    """results[dataset][system] = {'test': {...}, 'dev': {...}, 'seeds': n}  (mean over seeds)"""
    out = defaultdict(dict)
    for ds_dir in sorted(RES.iterdir()):
        if not ds_dir.is_dir() or ds_dir.name in ("tuning", "logs", "smoke"):
            continue
        ds = ds_dir.name
        cl = load_json(ds_dir / "classic" / "metrics.json")
        if cl:
            for sysname, m in cl.items():
                if sysname == "crf_tuning":
                    continue
                out[ds][sysname] = {"test": [m["test"]], "dev": [m["dev"]], "extra": m}
        for run in sorted(ds_dir.glob("*_s*")):
            m = load_json(run / "metrics.json")
            if not m:
                continue
            sysname = run.name.rsplit("_s", 1)[0]
            d = out[ds].setdefault(sysname, {"test": [], "dev": [], "extra": {}, "runs": []})
            d["test"].append(m["test"])
            d["dev"].append(m["dev"])
            d["runs"].append(run.name)
            if "ablation" in m:
                d["extra"]["ablation"] = m["ablation"]
            d["extra"].setdefault("train_seconds", []).append(m["train_seconds"])
            d["extra"]["n_params"] = m["n_params"]
    # aggregate
    agg = {}
    for ds, systems in out.items():
        agg[ds] = {}
        for sysname, d in systems.items():
            keys = d["test"][0].keys()
            agg[ds][sysname] = {
                "test": {k: float(np.mean([t[k] for t in d["test"]])) for k in keys if isinstance(d["test"][0][k], (int, float))},
                "test_std": {k: float(np.std([t[k] for t in d["test"]])) for k in keys if isinstance(d["test"][0][k], (int, float))},
                "dev": {k: float(np.mean([t[k] for t in d["dev"]])) for k in d["dev"][0] if isinstance(d["dev"][0][k], (int, float))},
                "n_seeds": len(d["test"]),
                "extra": d["extra"],
            }
    return agg


REFERENCE = {  # published numbers on the same test sets (where available)
    "wikihan": [("GRU \\citep{meloni2021ab}, as run by \\citet{lu2024reflex}", 55.58, 0.7360, 0.1724, 0.0686, 0.7426),
                ("Transformer \\citep{kim2023transformed}, as run by \\citet{lu2024reflex}", 54.62, 0.7453, 0.1746, 0.0696, 0.7393),
                ("GRU-BS + Transformer reranker \\citep{lu2024reflex}", 57.26, 0.7029, 0.1646, 0.0658, 0.7520)],
    "romphon": [("GRU \\citep{meloni2021ab}, public subset \\citep{kim2023transformed}", 36.68, 1.4581, 0.1815, 0.0592, 0.7435),
                ("Transformer \\citep{kim2023transformed}, public subset", 41.38, 1.2516, 0.1573, 0.0550, 0.7790)],
    "romorth": [("GRU \\citep{meloni2021ab}, public subset \\citep{kim2023transformed}", 38.89, 1.3189, 0.1505, None, 0.7742),
                ("Transformer \\citep{kim2023transformed}, public subset", 45.53, 1.1622, 0.1343, None, 0.7989)],
    "protorom": [("Transformer \\citep{dinu2024verba} (their split)", 73.1, 0.51, 0.08, None, None),
                 ("Flan-T5 \\citep{dinu2024verba} (their split)", 65.5, 0.73, 0.09, None, None)],
    "protorom_all5": [("CRF + reranking \\citep{dinu2024verba} (their split)", 60.4, 0.80, 0.12, None, None),
                      ("Transformer \\citep{dinu2024verba} (their split)", 59.9, 0.72, 0.11, None, None),
                      ("Flan-T5 \\citep{dinu2024verba} (their split)", 55.0, 1.03, 0.15, None, None)],
    "hou": [("GRU \\citep{meloni2021ab}, as run by \\citet{lu2024reflex}", 34.63, 1.0916, 0.2479, 0.0914, 0.6697),
            ("Transformer \\citep{kim2023transformed}, as run by \\citet{lu2024reflex}", 39.01, 0.9904, 0.2233, 0.0875, 0.6955)],
}

ORDER = ["copy_IT", "copy_Italian", "copy_Hakka", "majority", "knn", "logreg", "crf", "gru", "gru_phon",
         "transformer", "transformer_phon", "transformer_cont"]


def lenient(form: str) -> str:
    """Proto-Romance normalisation used for the lenient accuracy on ProtoRom.

    Maps a dictionary Latin form and its automatic reconstruction to a common
    'spoken Latin' shape, following the categories that the linguists of
    Dinu et al. (2024) considered acceptable variants: accusative -m dropped,
    nominative -us -> -u, ae/oe/au monophthongised, h lost, ph/th/ch -> f/t/c,
    y -> i, geminates simplified."""
    import re
    import unicodedata
    # vowel-length marks and other diacritics (LLMs often add dictionary macrons) are ignored
    f = "".join(c for c in unicodedata.normalize("NFD", form) if unicodedata.category(c) != "Mn")
    f = re.sub(r"m$", "", f)
    f = re.sub(r"us$", "u", f)
    f = f.replace("ae", "e").replace("oe", "e").replace("au", "o")
    f = f.replace("ph", "f").replace("th", "t").replace("ch", "c").replace("y", "i")
    f = f.replace("h", "")
    f = re.sub(r"([bcdfglmnprst])\1", r"\1", f)
    return f


def lenient_accuracy(path: Path) -> float | None:
    if not path.exists():
        return None
    n = ok = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            n += 1
            ok += lenient("".join(d["pred"])) == lenient("".join(d["gold"]))
    return 100 * ok / max(1, n)


def lenient_table(agg):
    rows = []
    for s in ORDER:
        if s not in agg.get("protorom", {}):
            continue
        if s in ("gru", "transformer", "gru_phon", "transformer_phon", "transformer_cont"):
            path = RES / "protorom" / f"{s}_s0" / "predictions_test.jsonl"
        else:
            path = RES / "protorom" / "classic" / f"predictions_{s}_test.jsonl"
        la = lenient_accuracy(path)
        if la is None:
            continue
        strict = agg["protorom"][s]["test"]["acc"]
        rows.append(f"{SYSTEM_LABEL.get(s, s)} & {strict:.2f} & {la:.2f} & +{la - strict:.2f} \\\\")
    (TAB / "lenient.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\nSystem (ProtoRom, seed 0) & strict ACC\\,\\% & lenient ACC\\,\\% & gain \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def results_table(agg, ds, fname, phonetic):
    systems = [s for s in ORDER if s in agg.get(ds, {})]
    cols = "lrrrr" + ("r" if phonetic else "") + "r"
    head = "System & ACC\\,\\% $\\uparrow$ & PED $\\downarrow$ & NED $\\downarrow$ & BCFS $\\uparrow$" + \
           (" & FER $\\downarrow$" if phonetic else "") + " & Cov@5 \\\\"
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", head, "\\midrule"]
    best_acc = max((agg[ds][s]["test"]["acc"] for s in systems), default=0)
    for s in systems:
        m = agg[ds][s]["test"]
        sd = agg[ds][s]["test_std"]
        n = agg[ds][s]["n_seeds"]
        acc = f"\\textbf{{{m['acc']:.2f}}}" if abs(m["acc"] - best_acc) < 1e-9 else f"{m['acc']:.2f}"
        if n > 1:
            acc += f"\\,$\\pm${sd['acc']:.1f}"
        row = f"{SYSTEM_LABEL.get(s, s)} & {acc} & {m['ped']:.3f} & {m['ned']:.3f} & {m['bcfs']:.3f}"
        if phonetic:
            row += f" & {fmt(m.get('fer'), 4)}"
        row += f" & {fmt(m.get('cov@5'), 1)} \\\\"
        lines.append(row)
    if ds in REFERENCE:
        lines.append("\\midrule")
        for name, acc, ped, ned, fer, bcfs in REFERENCE[ds]:
            row = f"\\emph{{{name}}} & {acc:.2f} & {fmt(ped, 3)} & {fmt(ned, 3)} & {fmt(bcfs, 3)}"
            if phonetic:
                row += f" & {fmt(fer, 4)}"
            row += " & -- \\\\"
            lines.append(row)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def results_figure(agg):
    datasets = [d for d in ["protorom", "protorom_all5", "romphon", "romorth", "wikihan", "hou"] if d in agg]
    systems = ["majority", "crf", "gru", "transformer"]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    w = 0.8 / len(systems)
    for i, s in enumerate(systems):
        vals = [agg[d].get(s, {}).get("test", {}).get("acc", 0) for d in datasets]
        errs = [agg[d].get(s, {}).get("test_std", {}).get("acc", 0) for d in datasets]
        ax.bar(np.arange(len(datasets)) + i * w, vals, w, yerr=errs, label=SYSTEM_LABEL[s], color=PALETTE[i], capsize=2)
    ax.set_xticks(np.arange(len(datasets)) + w * (len(systems) - 1) / 2)
    ax.set_xticklabels([DATASET_LABEL[d].replace("\\'", "").replace(" (", "\n(") for d in datasets], fontsize=8)
    ax.set_ylabel("test accuracy (%)")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    fig.savefig(FIG / "results_accuracy.pdf")
    plt.close(fig)


def preprocessing_table(agg):
    rows = []
    variants = [("protorom", "transformer_12ep_s0", "lemmas (default)"),
                ("protorom_raw", "transformer_s0", "dictionary word forms"),
                ("protorom_nodia", "transformer_s0", "lemmas, diacritics stripped"),
                ("protorom", "transformer_phon_s0", "lemmas + PanPhon features")]
    for ds, run, label in variants:   # Transformer, equal 12-epoch budget on full ProtoRom (seed 0)
        m = load_json(RES / ds / run / "metrics.json")
        if m:
            rows.append(f"Transformer (ProtoRom, 12 ep.) & {label} & {m['test']['acc']:.2f} & {m['test']['ped']:.3f} & "
                        f"{m['test']['ned']:.3f} & {m['test']['bcfs']:.3f} \\\\")
    for ds, label in [("protorom_all5", "lemmas (default)"), ("protorom_all5_raw", "dictionary word forms"),
                      ("protorom_all5_nodia", "lemmas, diacritics stripped")]:
        for sysname, syslabel in [("crf", "CRF ensemble"), ("logreg", "LogReg ensemble")]:
            if ds in agg and sysname in agg[ds]:
                m = agg[ds][sysname]["test"]
                rows.append(f"{syslabel} (ProtoRom-all5) & {label} & {m['acc']:.2f} & {m['ped']:.3f} & {m['ned']:.3f} & {m['bcfs']:.3f} \\\\")
    (TAB / "preprocessing.tex").write_text(
        "\\begin{tabular}{llrrrr}\n\\toprule\nSystem & Input representation & ACC\\,\\% & PED & NED & BCFS \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def embedding_table(agg):
    rows = []
    for ds in ["protorom", "romphon", "wikihan"]:
        for base in ["transformer", "gru"]:
            a, b = agg.get(ds, {}).get(base), agg.get(ds, {}).get(base + "_phon")
            if ds == "protorom" and base == "transformer":   # equal 12-epoch budget reference
                a = agg.get(ds, {}).get("transformer_12ep")
            if a and b:
                fer_a = fmt(a["test"].get("fer"), 4)
                fer_b = fmt(b["test"].get("fer"), 4)
                rows.append(f"{DATASET_LABEL[ds]} & {SYSTEM_LABEL[base]} & {a['test']['acc']:.2f} & {a['test']['ped']:.3f} & {fer_a}"
                            f" & {b['test']['acc']:.2f} & {b['test']['ped']:.3f} & {fer_b} \\\\")
    (TAB / "embeddings.tex").write_text(
        "\\begin{tabular}{llrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{learned embeddings} & \\multicolumn{3}{c}{+ PanPhon features} \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nDataset & Model & ACC\\,\\% & PED & FER & ACC\\,\\% & PED & FER \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def tuning_table():
    rows = []
    for run in sorted((RES / "tuning" / "wikihan").glob("*")):
        cfg = load_json(run / "config.json")
        if not cfg:
            continue
        m = load_json(run / "metrics.json")
        if cfg["model"] == "transformer":
            desc = f"$d$={cfg['d_model']}, L={cfg['layers']}, ff={cfg['ff']}, drop={cfg['dropout']}, lr={cfg['lr']:g}, ls={cfg['label_smoothing']}, B={cfg['batch']}"
        else:
            desc = f"h={cfg['hidden']}, L={cfg['layers']}, drop={cfg['dropout']}, lr={cfg['lr']:g}, B={cfg['batch']}"
        if m:
            rows.append((cfg["model"], desc, cfg["n_params"], m["dev"]["acc"], m["dev"]["ped"], str(m["best_epoch"]), ""))
        elif (run / "log.csv").exists():  # stopped early under the compute budget: report the log
            with open(run / "log.csv", encoding="utf-8") as f:
                log = list(csv.DictReader(f))
            if not log:
                continue
            best = min(log, key=lambda r: float(r["dev_ped"]))
            secs = np.mean([float(r["seconds"]) for r in log])
            rows.append((cfg["model"], desc, cfg["n_params"], float(best["dev_acc"]), float(best["dev_ped"]),
                         f"{best['epoch']}/{len(log)}", f"$\\dagger$ ({secs:.0f} s/ep)"))
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule", "Model & Configuration & Params & Dev ACC\\,\\% & Dev PED & Best ep. \\\\", "\\midrule"]
    for model, desc, n, acc, ped, ep, note in rows:
        lines.append(f"{model} & {desc} & {n / 1000:.0f}k & {acc:.2f} & {ped:.3f} & {ep} {note} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tuning.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def _load_correct(path: Path) -> dict[str, bool]:
    out = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["id"]] = d["pred"] == d["gold"]
    return out


def significance_table(n_boot: int = 2000, seed: int = 0):
    """Bootstrap 95% confidence intervals of test accuracy and paired-bootstrap
    p-values between consecutive systems (seed-0 runs)."""
    rng = np.random.default_rng(seed)
    lines = ["\\begin{tabular}{llrrr}", "\\toprule",
             "Dataset & System & ACC\\,\\% & 95\\% CI & $p$ vs.\\ previous row \\\\", "\\midrule"]
    for ds in ["protorom", "wikihan", "romphon"]:
        systems = []
        for s in ["crf", "gru", "transformer", "transformer_12ep", "transformer_phon"]:
            path = (RES / ds / "classic" / "predictions_crf_test.jsonl") if s == "crf" else \
                (run_dir(ds, s) / "predictions_test.jsonl")
            c = _load_correct(path)
            if c:
                systems.append((s, c))
        prev = None
        for s, c in systems:
            ids = sorted(c)
            x = np.array([c[i] for i in ids], dtype=float)
            boots = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p_txt = "--"
            if prev is not None:
                common = [i for i in ids if i in prev]
                a = np.array([c[i] for i in common], dtype=float)
                b = np.array([prev[i] for i in common], dtype=float)
                diff = a - b
                obs = diff.mean()
                # paired bootstrap: probability that the sign of the difference flips
                bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
                p = float(np.mean(bs <= 0) if obs > 0 else np.mean(bs >= 0))
                p_txt = f"{p:.3f}" if p >= 0.001 else "$<$0.001"
            lines.append(f"{DATASET_LABEL[ds]} & {SYSTEM_LABEL.get(s, s)} & {100 * x.mean():.2f} & "
                         f"[{100 * lo:.1f}, {100 * hi:.1f}] & {p_txt} \\\\")
            prev = c
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_preds(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                out[d["id"]] = d
    return out


def combination_table():
    """Post-hoc combinations of the trained systems (seed 0) from their prediction files:
    the agreement-based ensembles are cheap and fully explainable."""
    lines = ["\\begin{tabular}{llrr}", "\\toprule", "Dataset & Strategy & ACC\\,\\% & PED \\\\", "\\midrule"]
    for ds in ["protorom", "wikihan", "romphon"]:
        crf = _load_preds(RES / ds / "classic" / "predictions_crf_test.jsonl")
        gru = _load_preds(run_dir(ds, "gru") / "predictions_test.jsonl")
        trf = _load_preds(run_dir(ds, "transformer") / "predictions_test.jsonl")
        if not (crf and trf):
            continue
        ids = [i for i in trf if i in crf and (not gru or i in gru)]
        golds = [trf[i]["gold"] for i in ids]
        strategies = {
            "Transformer top-1": [trf[i]["pred"] for i in ids],
            "CRF ensemble top-1": [crf[i]["pred"] for i in ids],
            "CRF top-1 if in Transformer top-5, else Transformer": [
                crf[i]["pred"] if crf[i]["pred"] in trf[i]["cands"][:5] else trf[i]["pred"] for i in ids],
            "Transformer top-1 if in CRF candidates, else CRF": [
                trf[i]["pred"] if trf[i]["pred"] in crf[i]["cands"] else crf[i]["pred"] for i in ids],
        }
        if gru:
            def vote(i):
                c = Counter(["".join(x) for x in (trf[i]["pred"], gru[i]["pred"], crf[i]["pred"])])
                best, n = c.most_common(1)[0]
                return list(best) if n >= 2 else trf[i]["pred"]
            strategies["Majority of CRF / GRU / Transformer (tie: Transformer)"] = [vote(i) for i in ids]
        strategies["Oracle (any of CRF, Transformer correct)"] = [
            trf[i]["gold"] if (trf[i]["pred"] == trf[i]["gold"] or crf[i]["pred"] == crf[i]["gold"]) else trf[i]["pred"]
            for i in ids]
        for name, preds in strategies.items():
            m = evaluate(preds, golds)
            lines.append(f"{DATASET_LABEL[ds]} & {name} & {m['acc']:.2f} & {m['ped']:.3f} \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "combination.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def crf_per_language_table():
    """Single-language CRF accuracy on the test items that contain the language, and the
    ensemble accuracy, per dataset (from results/<ds>/classic/metrics.json)."""
    lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Dataset & Language & $n$ & ACC\\,\\% & PED \\\\", "\\midrule"]
    for ds in ["protorom", "romphon", "wikihan"]:
        m = load_json(RES / ds / "classic" / "metrics.json")
        if not m or "crf" not in m:
            continue
        for l, v in m["crf"]["per_language_test"].items():
            lines.append(f"{DATASET_LABEL[ds]} & {l} & {v['n']} & {v['acc']:.2f} & {v['ped']:.3f} \\\\")
        lines.append(f"{DATASET_LABEL[ds]} & \\emph{{ensemble (all reflexes)}} & {m['crf']['test']['n']} & "
                     f"{m['crf']['test']['acc']:.2f} & {m['crf']['test']['ped']:.3f} \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "crf_per_language.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def improvements_table():
    """ProtoRom improvement study: controlled GRU variants, decoding, CRF-consistency re-ranking, ensembles."""
    rows = []

    def add(label, m, note=""):
        if m:
            rows.append(f"{label} & {m['dev']['acc']:.2f} & {m['test']['acc']:.2f} & {m['test']['ped']:.3f} & "
                        f"{m['test'].get('cov@5', float('nan')):.1f} & {note} \\\\")

    add("GRU, batch 64, 12 epochs (Table~\\ref{tab:protorom})", load_json(RES / "protorom" / "gru_s0" / "metrics.json"))
    craw = load_json(RES / "protorom_raw" / "classic" / "metrics.json")
    if craw:
        add("CRF ensemble on dictionary word forms (Table~\\ref{tab:protorom}: lemmas, 60.38)", craw["crf"])
    add("GRU, batch 32, 20 epochs", load_json(RES / "protorom" / "gru_b32_s0" / "metrics.json"))
    add("\\quad + dictionary word forms instead of lemmas", load_json(RES / "protorom_raw" / "gru_b32_s0" / "metrics.json"))
    add("\\quad + 20,705 single-reflex training sets", load_json(RES / "protorom" / "gru_single_s0" / "metrics.json"))
    add("\\quad + word forms + single-reflex sets + augmentation", load_json(RES / "protorom_raw" / "gru_all_s0" / "metrics.json"))
    add("\\quad + word forms + single-reflex sets (no augmentation)", load_json(RES / "protorom_raw" / "gru_noaug_s0" / "metrics.json"))
    for seed in (1, 2):
        add(f"\\quad best configuration, seed {seed}", load_json(RES / "protorom_raw" / f"gru_all_s{seed}" / "metrics.json"))
    for tag in ("beam5_alpha0.6", "beam5_alpha1", "beam10_alpha0"):
        m = load_json(RES / "protorom" / "gru_s0" / f"metrics_{tag}.json")
        add(f"GRU (batch 64) decoded with {tag.replace('_', ', ').replace('alpha', 'length penalty ')}", m)
    tta = load_json(RES / "protorom_raw" / "gru_all_s0" / "metrics_tta.json")
    if tta:
        add("augmented GRU, test-time augmentation (6 reflex orders, fused beams)", tta)
    rr = load_json(RES / "protorom_raw" / "gru_all_s0" / "rerank_crf_tta.json")
    if rr:
        rows.append(f"augmented GRU, test-time augmentation + CRF-consistency re-ranking of the 10-best ($\\lambda$={rr['best_lambda']:g}) & -- & "
                    f"{rr['test_reranked']['acc']:.2f} & {rr['test_reranked']['ped']:.3f} & -- & base {rr['test_base']['acc']:.2f} \\\\")
    rp = load_json(RES / "protorom_raw" / "gru_all_s0" / "rerank_p2d_tta.json")
    if rp:
        for key, label in [("test_p2d_only", "reflex-prediction re-ranking only"), ("test_combined", "reflex-prediction + CRF-consistency re-ranking")]:
            m = rp.get(key)
            if m:
                rows.append(f"augmented GRU, test-time augmentation + {label} ($\\lambda$={m['lambda']:g}, $\\mu$={m['mu']:g}) & -- & "
                            f"{m['acc']:.2f} & {m['ped']:.3f} & -- & \\\\")
    for seed in (1, 2):
        add(f"augmented GRU, seed {seed}", load_json(RES / "protorom_raw" / f"gru_all_s{seed}" / "metrics.json"))
    add("augmented Transformer on word forms (single stage)", load_json(RES / "protorom_raw" / "transformer_all_s0" / "metrics.json"))
    p2d = load_json(RES / "protorom_raw" / "p2d_gru_s0" / "metrics.json")
    if p2d:
        rows.append(f"\\emph{{reflex-prediction GRU (proto $\\to$ daughter), reflex accuracy}} & {p2d['dev']['acc']:.2f} & {p2d['test']['acc']:.2f} & {p2d['test']['ped']:.3f} & -- & \\\\")
    rr = load_json(RES / "protorom" / "gru_s0" / "rerank_crf.json")
    if rr:
        rows.append(f"GRU (batch 64) + CRF-consistency re-ranking ($\\lambda$={rr['best_lambda']:g}) & -- & "
                    f"{rr['test_reranked']['acc']:.2f} & {rr['test_reranked']['ped']:.3f} & -- & base {rr['test_base']['acc']:.2f} \\\\")
    for run, label in [("protorom/transformer_cont_s0", "Transformer (2 stages)"),
                       ("protorom_raw/gru_b32_s0", "GRU on word forms"),
                       ("protorom_raw/gru_all_s0", "augmented GRU (word forms + single-reflex sets)"),
                       ("protorom_raw/transformer_all_s0", "augmented Transformer on word forms")]:
        rr = load_json(RES / run / "rerank_crf.json")
        if rr:
            rows.append(f"{label} + CRF-consistency re-ranking ($\\lambda$={rr['best_lambda']:g}) & -- & "
                        f"{rr['test_reranked']['acc']:.2f} & {rr['test_reranked']['ped']:.3f} & -- & base {rr['test_base']['acc']:.2f} \\\\")
    ens = load_json(RES / "protorom" / "ensemble.json")
    if ens:
        for name, m in ens.items():
            rows.append(f"{name} & -- & {m['acc']:.2f} & {m['ped']:.3f} & -- & \\\\")
    ens2 = load_json(RES / "protorom" / "ensemble2.json")
    if ens2:
        for name, m in ens2.items():
            if name.startswith("majority") or name.startswith("oracle"):
                rows.append(f"Round 2: {name} & -- & {m['acc']:.2f} & {m['ped']:.3f} & -- & \\\\")
    (TAB / "improvements.tex").write_text(
        "\\begin{tabular}{lrrrrl}\n\\toprule\nSystem (ProtoRom) & Dev ACC & Test ACC & PED & Cov@5 & \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def improvements3_table():
    """Third round on ProtoRom: decoding ensembles, lexicon-aware re-ranking, copy mechanism, continued training."""
    rows = []

    def add(label, m, note=""):
        if m:
            rows.append(f"{label} & {m['dev']['acc']:.2f} & {m['test']['acc']:.2f} & {m['test']['ped']:.3f} & "
                        f"{m['test'].get('cov@5', float('nan')):.1f} & {m['test'].get('cov@10', float('nan')):.1f} & {note} \\\\")

    def add_rerank(label, rl):
        if rl:
            rows.append(f"{label} + CRF + lexicon re-ranking ($\\lambda$={rl['best_lambda']:g}, $\\mu$={rl['best_mu']:g}) & -- & "
                        f"\\textbf{{{rl['test_reranked']['acc']:.2f}}} & {rl['test_reranked']['ped']:.3f} & -- & -- & "
                        f"beam {rl['test_base']['acc']:.2f}, CRF only {rl['test_crf_only']['acc']:.2f} \\\\")

    raw = RES / "protorom_raw"
    rows.append("\\multicolumn{7}{l}{\\emph{Models (beam 5, canonical reflex order)}} \\\\")
    add("augmented GRU, seed 0 (round 1)", load_json(raw / "gru_all_s0" / "metrics.json"))
    add("augmented GRU with copy mechanism (pointer-generator), seed 0", load_json(raw / "gru_copy_s0" / "metrics.json"))
    add("augmented GRU, seed 0 continued for 10 epochs (lr $10^{-3}$)", load_json(raw / "gru_all_cont_s0" / "metrics.json"))
    add("decoding ensemble of the 3 augmented GRU seeds (mean log-probability)", load_json(raw / "gru_all_ens" / "metrics.json"))
    rows.append("\\midrule")
    rows.append("\\multicolumn{7}{l}{\\emph{Test-time augmentation (6 reflex orders, fused 10-best)}} \\\\")
    for run, label in [("gru_all_s0", "augmented GRU, seed 0"), ("gru_all_s1", "augmented GRU, seed 1"),
                       ("gru_all_s2", "augmented GRU, seed 2"), ("gru_copy_s0", "copy GRU"),
                       ("gru_all_cont_s0", "continued GRU"), ("gru_all_ens", "3-seed decoding ensemble"),
                       ("gru_all_ens4", "4-model decoding ensemble (continued seed 0, seeds 1, 2, copy GRU)"),
                       ("gru_tr_ens4", "mixed decoding ensemble (3 GRU seeds + augmented Transformer)"),
                       ("ens5", "5-model decoding ensemble (continued seed 0, seeds 1, 2, copy GRU, Transformer)")]:
        add(f"{label}, TTA", load_json(raw / run / "metrics_tta.json"))
    rows.append("\\midrule")
    rows.append("\\multicolumn{7}{l}{\\emph{Re-ranking of the fused 10-best (5-best for the models without TTA)}} \\\\")
    for run, label, suf in [("gru_all_s0", "augmented GRU, seed 0, TTA", "_tta"), ("gru_all_s1", "augmented GRU, seed 1, TTA", "_tta"),
                            ("gru_all_s2", "augmented GRU, seed 2, TTA", "_tta"), ("gru_copy_s0", "copy GRU, TTA", "_tta"),
                            ("gru_all_cont_s0", "continued GRU, TTA", "_tta"), ("gru_all_ens", "3-seed decoding ensemble, TTA", "_tta"),
                            ("gru_all_ens4", "4-model decoding ensemble, TTA", "_tta"),
                            ("gru_tr_ens4", "mixed decoding ensemble, TTA", "_tta"),
                            ("ens5", "5-model decoding ensemble, TTA", "_tta"),
                            ("transformer_all_s0", "augmented Transformer", ""), ("gru_b32_s0", "word-form GRU", "")]:
        add_rerank(label, load_json(raw / run / f"rerank_lex{suf}.json"))
    ens3 = load_json(RES / "protorom" / "ensemble3.json")
    if ens3:
        rows.append("\\midrule")
        rows.append("\\multicolumn{7}{l}{\\emph{System combinations (majority vote)}} \\\\")
        for name, m in ens3.items():
            if name.startswith("majority") or name.startswith("oracle"):
                rows.append(f"{name} & -- & {m['acc']:.2f} & {m['ped']:.3f} & -- & -- & \\\\")
    (TAB / "improvements3.tex").write_text(
        "\\begin{tabular}{lrrrrrl}\n\\toprule\nSystem (ProtoRom) & Dev ACC & Test ACC & PED & Cov@5 & Cov@10 & \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def significance3_table(n_boot: int = 2000, seed: int = 0):
    """Round 3 on ProtoRom: bootstrap 95% CIs and paired-bootstrap p-values along the final pipeline
    (each row against the previous one)."""
    rng = np.random.default_rng(seed)
    raw = RES / "protorom_raw"
    steps = [("augmented GRU, seed 0, beam 5", raw / "gru_all_s0" / "predictions_test.jsonl"),
             ("+ test-time augmentation (fused 10-best)", raw / "gru_all_s0" / "predictions_test_tta.jsonl"),
             ("+ CRF-consistency re-ranking", raw / "gru_all_s0" / "predictions_test_tta_rerank_crf.jsonl"),
             ("+ lexicon term", raw / "gru_all_s0" / "predictions_test_tta_rerank_lex.jsonl"),
             ("3-seed decoding ensemble, TTA, CRF + lexicon re-ranking", raw / "gru_all_ens" / "predictions_test_tta_rerank_lex.jsonl"),
             ("4-model decoding ensemble, TTA, CRF + lexicon re-ranking", raw / "gru_all_ens4" / "predictions_test_tta_rerank_lex.jsonl"),
             ("mixed decoding ensemble (3 GRUs + Transformer), TTA, CRF + lexicon re-ranking", raw / "gru_tr_ens4" / "predictions_test_tta_rerank_lex.jsonl"),
             ("5-model decoding ensemble, TTA, CRF + lexicon re-ranking", raw / "ens5" / "predictions_test_tta_rerank_lex.jsonl"),
             ("majority vote of all systems", RES / "protorom" / "ensemble3_majority_test.jsonl")]
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Pipeline step (ProtoRom test) & ACC\\,\\% & 95\\% CI & $p$ vs.\\ previous row \\\\", "\\midrule"]
    prev = None
    for label, path in steps:
        c = _load_correct(path)
        if not c:
            continue
        ids = sorted(c)
        x = np.array([c[i] for i in ids], dtype=float)
        boots = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p_txt = "--"
        if prev is not None:
            common = [i for i in ids if i in prev]
            diff = np.array([c[i] for i in common], dtype=float) - np.array([prev[i] for i in common], dtype=float)
            obs = diff.mean()
            bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
            p = float(np.mean(bs <= 0) if obs > 0 else np.mean(bs >= 0))
            p_txt = f"{p:.3f}" if p >= 0.001 else "$<$0.001"
        lines.append(f"{label} & {100 * x.mean():.2f} & [{100 * lo:.1f}, {100 * hi:.1f}] & {p_txt} \\\\")
        prev = c
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "significance3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def wikihan_ensemble_table(n_boot: int = 2000, seed: int = 0):
    """Round 3 on WikiHan (official split): decoding ensembles of the four seed-0 models, with a paired
    bootstrap against the single GRU."""
    rng = np.random.default_rng(seed)
    W = RES / "wikihan"
    rows = [("GRU", W / "gru_s0"), ("GRU + PanPhon", W / "gru_phon_s0"), ("Transformer", W / "transformer_s0"),
            ("Transformer + PanPhon", W / "transformer_phon_s0"),
            ("ensemble of the two GRUs (mean log-probability)", W / "ens_gru2"),
            ("ensemble of the two Transformers", W / "ens_tr2"),
            ("ensemble of all four models", W / "ens4"),
            ("ensemble of all four models (mean probability)", W / "ens4prob")]
    ref = _load_correct(W / "gru_s0" / "predictions_test.jsonl")
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
             "System (WikiHan, official test set) & Dev ACC & Test ACC & PED & FER & Cov@5 & $p$ vs.\\ GRU \\\\", "\\midrule"]
    for label, run in rows:
        m = load_json(run / "metrics.json")
        if not m:
            continue
        p_txt = "--"
        c = _load_correct(run / "predictions_test.jsonl")
        if ref and c and run.name != "gru_s0":
            common = [i for i in sorted(c) if i in ref]
            diff = np.array([c[i] for i in common], dtype=float) - np.array([ref[i] for i in common], dtype=float)
            obs = diff.mean()
            bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
            p = float(np.mean(bs <= 0) if obs > 0 else np.mean(bs >= 0))
            p_txt = f"{p:.3f}" if p >= 0.001 else "$<$0.001"
        t = m["test"]
        lines.append(f"{label} & {m['dev']['acc']:.2f} & {t['acc']:.2f} & {t['ped']:.3f} & {t.get('fer', float('nan')):.3f} & "
                     f"{t.get('cov@5', float('nan')):.1f} & {p_txt} \\\\")
    lines += ["\\midrule", "\\multicolumn{7}{l}{published: GRU 55.6, Transformer 54.6 (Kim et al., 2023); re-ranked 57.3 (Lu et al., 2024)} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    (TAB / "wikihan_ensembles.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def hparams_table(agg):
    """Final hyper-parameters, parameter counts and training time per dataset/model (seed 0)."""
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "Dataset & Model & Params & Best epoch & Train time (min) & Decode (s) \\\\", "\\midrule"]
    for ds in ["protorom", "protorom_all5", "romphon", "romorth", "wikihan", "hou"]:
        for s in ["gru", "transformer", "gru_phon", "transformer_phon"]:
            run = RES / ds / f"{s}_s0"
            cfg, m = load_json(run / "config.json"), load_json(run / "metrics.json")
            if not cfg or not m:
                continue
            dec = m["test"].get("decode_seconds")
            lines.append(f"{DATASET_LABEL[ds]} & {SYSTEM_LABEL[s]} & {cfg['n_params'] / 1000:.0f}k & {m['best_epoch']} & "
                         f"{m['train_seconds'] / 60:.0f} & {dec:.0f} \\\\" if dec is not None else
                         f"{DATASET_LABEL[ds]} & {SYSTEM_LABEL[s]} & {cfg['n_params'] / 1000:.0f}k & {m['best_epoch']} & "
                         f"{m['train_seconds'] / 60:.0f} & -- \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "hparams.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # configuration summary of the transformer / gru (seed 0, protorom or wikihan)
    for s in ["transformer", "gru"]:
        for ds in ["protorom", "wikihan"]:
            cfg = load_json(RES / ds / f"{s}_s0" / "config.json")
            if cfg:
                keys = ["d_model", "layers", "heads", "ff", "hidden", "dropout", "lr", "label_smoothing", "batch",
                        "warmup_epochs", "epochs", "patience", "beam"]
                txt = ", ".join(f"{k.replace('_', chr(92) + '_')}={cfg[k]}" for k in keys if k in cfg)
                (TAB / f"config_{s}.tex").write_text(txt + "\n", encoding="utf-8")
                break


def ablation_figure(agg):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    for ax, ds in zip(axes, ["protorom", "romphon", "wikihan"]):
        drawn = False
        for i, s in enumerate(["transformer", "gru"]):
            abl = agg.get(ds, {}).get(s, {}).get("extra", {}).get("ablation")
            if not abl:
                continue
            langs = [l for l in abl if l != "none"]
            drops = [abl[l]["with"]["acc"] - abl[l]["without"]["acc"] for l in langs]
            ax.bar(np.arange(len(langs)) + i * 0.4, drops, 0.4, label=SYSTEM_LABEL[s], color=PALETTE[i])
            ax.set_xticks(np.arange(len(langs)) + 0.2)
            ax.set_xticklabels(langs, rotation=45 if len(langs) > 5 else 0)
            drawn = True
        if drawn:
            ax.set_title(DATASET_LABEL[ds])
            ax.set_ylabel("accuracy drop when removed (pp)")
            ax.axhline(0, color="k", lw=0.5)
            ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "ablation.pdf")
    plt.close(fig)


def learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, ds in zip(axes, ["protorom", "wikihan"]):
        for i, s in enumerate(["transformer_s0", "gru_s0", "transformer_phon_s0", "transformer_cont_s0"]):
            p = RES / ds / s / "log.csv"
            if not p.exists():
                continue
            with open(p, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            offset = 0
            if s == "transformer_cont_s0":  # second stage continues the first-stage epochs
                with open(RES / ds / "transformer_s0" / "log.csv", encoding="utf-8") as f:
                    offset = len(list(csv.DictReader(f)))
            ax.plot([int(r["epoch"]) + offset for r in rows], [float(r["dev_acc"]) for r in rows],
                    label=s.replace("_s0", "").replace("_cont", " (2nd stage)"), color=PALETTE[i])
        ax.set_xlabel("epoch")
        ax.set_ylabel("dev accuracy (%)")
        ax.set_title(DATASET_LABEL[ds])
        ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "learning_curves.pdf")
    plt.close(fig)


def accuracy_by_n_reflexes(agg):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    for i, s in enumerate(["crf", "gru", "transformer"]):
        p = (RES / "protorom" / "classic" / "predictions_crf_test.jsonl") if s == "crf" else \
            (run_dir("protorom", s) / "predictions_test.jsonl")
        if not p.exists():
            continue
        by_n = defaultdict(list)
        with open(p, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                by_n[len(d["daughters"])].append(d["pred"] == d["gold"])
        ns = sorted(by_n)
        ax.plot(ns, [100 * np.mean(by_n[n]) for n in ns], marker="o", label=SYSTEM_LABEL[s], color=PALETTE[i])
    ax.set_xlabel("number of reflexes in the cognate set")
    ax.set_ylabel("test accuracy (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "accuracy_by_n.pdf")
    plt.close(fig)


def error_analysis(ds="protorom", system="transformer"):
    p = run_dir(ds, system) / "predictions_test.jsonl"
    if not p.exists():
        return None
    ops = Counter()
    subs = Counter()
    pos = Counter()
    n_err = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["pred"] == d["gold"]:
                continue
            n_err += 1
            for op, a, b in edit_ops(d["pred"], d["gold"]):
                ops[op] += 1
                if op == "sub":
                    subs[(a, b)] += 1
            # position of the first error (relative)
            k = 0
            while k < min(len(d["pred"]), len(d["gold"])) and d["pred"][k] == d["gold"][k]:
                k += 1
            pos[round(k / max(1, len(d["gold"])), 1)] += 1
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    tot = sum(ops.values())
    axes[0].bar(["substitution", "deletion", "insertion"], [100 * ops["sub"] / tot, 100 * ops["del"] / tot, 100 * ops["ins"] / tot], color=PALETTE[:3])
    axes[0].set_ylabel("share of edit operations (%)")
    axes[0].set_title(f"edit operations ({n_err} errors)", fontsize=8)
    top = subs.most_common(12)
    axes[1].barh([f"{a} $\\to$ {b}" for (a, b), _ in top][::-1], [c for _, c in top][::-1], color=PALETTE[3])
    axes[1].set_title("top substitutions (pred $\\to$ gold)", fontsize=8)
    ks = sorted(pos)
    axes[2].bar([str(k) for k in ks], [pos[k] for k in ks], color=PALETTE[4])
    axes[2].set_xlabel("relative position of first error")
    axes[2].set_title("where errors start", fontsize=8)
    fig.suptitle(f"{DATASET_LABEL[ds].replace(chr(92) + chr(39), '')}: {SYSTEM_LABEL.get(system, system)} errors", fontsize=9)
    fig.savefig(FIG / f"errors_{ds}.pdf")
    plt.close(fig)
    return {"n_err": n_err, "ops": dict(ops), "top_subs": top}


def llm_tables():
    rows_rec, rows_rr, rows_cat = [], [], []
    for ds in ["protorom", "wikihan"]:
        m = load_json(RES / ds / "llm" / "metrics.json")
        if not m:
            continue
        for name, r in m.items():
            if name.startswith("reconstruct"):
                rows_rec.append(f"{DATASET_LABEL[ds]} & {r['model']} & {r['mode']} & {r['k'] if r['mode'] != 'zero' else 0} & {r['n']} & "
                                f"{r['acc']:.1f} & {r['ped']:.3f} & {r['ned']:.3f} & {r['seconds_per_item']:.0f} \\\\")
            elif name.startswith("rerank"):
                rows_rr.append(f"{DATASET_LABEL[ds]} & {r['model']} & {r['n']} & {r['model_top1']['acc']:.1f} & "
                               f"{r['llm_rerank']['acc']:.1f} & {r['oracle_acc']:.1f} & {r['changed']} \\\\")
            elif name.startswith("categorise"):
                cats = r["llm_categories"]
                rows_cat.append((ds, r))
    if rows_rec:
        (TAB / "llm_reconstruct.tex").write_text(
            "\\begin{tabular}{lllrrrrrr}\n\\toprule\nDataset & Model & Prompt & $k$ & $n$ & ACC\\,\\% & PED & NED & s/item \\\\\n\\midrule\n"
            + "\n".join(rows_rec) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    if rows_rr:
        (TAB / "llm_rerank.tex").write_text(
            "\\begin{tabular}{llrrrrr}\n\\toprule\nDataset & Model & $n$ & Top-1 ACC & LLM-reranked ACC & Oracle@5 & changed \\\\\n\\midrule\n"
            + "\n".join(rows_rr) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    if rows_cat:
        # Transformer errors on ProtoRom: naive prompt vs diff-augmented prompt vs rules
        entries = {r.get("prompt", "naive"): r for ds, r in rows_cat if ds == "protorom" and "transformer" in str(r)} or \
                  {r.get("prompt", "naive"): r for ds, r in rows_cat}
        m = load_json(RES / "protorom" / "llm" / "metrics.json") or {}
        naive = m.get("categorise_qwen2.5-7b_transformer_s0")
        diff = m.get("categorise_qwen2.5-7b_transformer_s0_diff")
        ref = diff or naive
        cats = ["ending", "vowel", "consonant", "cluster", "morphology", "other"]
        n = ref["n"]
        lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Category & LLM, naive prompt (\\%) & LLM, diff prompt (\\%) & Rules (\\%) \\\\", "\\midrule"]

        def pct(r, c):
            return f"{100 * r['llm_categories'].get(c, 0) / r['n']:.1f}" if r else "--"

        for c in cats:
            lines.append(f"{c} & {pct(naive, c)} & {pct(diff, c)} & {100 * ref['rule_categories'].get(c, 0) / n:.1f} \\\\")
        lines += ["\\midrule",
                  f"judged acceptable variant & {naive['acceptable_pct'] if naive else float('nan'):.1f} & {diff['acceptable_pct'] if diff else float('nan'):.1f} & 17.4 (lenient rule) \\\\",
                  f"agreement with the rules & {naive['agreement_pct'] if naive else float('nan'):.1f} & {diff['agreement_pct'] if diff else float('nan'):.1f} & -- \\\\",
                  "\\bottomrule", "\\end{tabular}"]
        (TAB / "error_categories.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        # figure
        fig, ax = plt.subplots(figsize=(4.2, 2.4))
        x = np.arange(len(cats))
        series = [("LLM, naive prompt", naive), ("LLM, diff prompt", diff), ("rule-based", None)]
        for i, (label, r) in enumerate(series):
            if label == "rule-based":
                vals = [100 * ref["rule_categories"].get(c, 0) / n for c in cats]
            elif r:
                vals = [100 * r["llm_categories"].get(c, 0) / r["n"] for c in cats]
            else:
                continue
            ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=label, color=PALETTE[i])
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30)
        ax.set_ylabel("share of errors (%)")
        ax.legend(fontsize=7, frameon=False)
        fig.savefig(FIG / "error_categories.pdf")
        plt.close(fig)


def main():
    stats = load_json(ROOT / "data" / "stats.json")
    dataset_figures(stats)
    dataset_table(stats)
    agg = collect()
    (RES / "summary.json").write_text(json.dumps(agg, indent=1, default=str), encoding="utf-8")
    for ds, info in DATASETS.items():
        if ds in agg:
            results_table(agg, ds, f"results_{ds}.tex", info["phonetic"])
    results_figure(agg)
    lenient_table(agg)
    preprocessing_table(agg)
    embedding_table(agg)
    tuning_table()
    hparams_table(agg)
    improvements_table()
    improvements3_table()
    significance_table()
    significance3_table()
    wikihan_ensemble_table()
    combination_table()
    crf_per_language_table()
    ablation_figure(agg)
    learning_curves()
    accuracy_by_n_reflexes(agg)
    error_analysis("protorom", "gru")          # the best model of the main table
    error_analysis("wikihan", "transformer")
    llm_tables()
    # console summary
    for ds in agg:
        print(f"== {ds}")
        for s in ORDER:
            if s in agg[ds]:
                m = agg[ds][s]["test"]
                print(f"   {s:18s} acc {m['acc']:6.2f}  ped {m['ped']:.3f}  bcfs {m['bcfs']:.3f}  seeds {agg[ds][s]['n_seeds']}")


if __name__ == "__main__":
    main()
