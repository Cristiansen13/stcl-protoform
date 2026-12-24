"""Round 14 report: the sweep (14a) and the seeds (14b) against the CPU-budget models of rounds 1-12.

    python scripts/r14_report.py            # tables + results/r14/sweep.json (the dev-best configs for 14b)
    python scripts/r14_report.py --pilot    # seconds per epoch of the pilot, and a time estimate per sweep run

Sweep: per dataset, every config's dev / test accuracy (beam 5), best epoch, epochs run, seconds per
epoch; the dev-best GRU and Transformer are marked and written out. 'rising' = the run used its whole
epoch budget and its best epoch is in the last tenth (the budget, not the model, still limits it).
Seeds: mean +- sd over the 5 seeds of each dev-best config; families: the mean over the 5 re-splits of
the per-re-split seed means (the protocol of the paper's family table).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R14 = ROOT / "results" / "r14"
FAMILIES = ["purus", "karen", "bai", "lalo", "burmish"]
# the CPU-budget single models the paper reports (round 2-4 recipes)
BASELINE = {
    "protorom_raw": {"gru": "protorom_raw/gru_all_s0", "transformer": "protorom_raw/transformer_all_s0"},
    "wikihan": {"gru": "wikihan/gru_s0", "transformer": "wikihan/transformer_s0"},
    "romphon": {"gru": "romphon/gru_s0", "transformer": "romphon/transformer_s0"},
    "romorth": {"transformer": "romorth/transformer_s0"},
    "hou": {"gru": "hou/gru_s0", "transformer": "hou/transformer_s0"},
    **{f"{f}_r{r}": {"gru": f"{f}_r{r}/gru_s0", "transformer": f"{f}_r{r}/transformer_s0"}
       for f in FAMILIES for r in range(5)},
}


def run_info(d: Path) -> dict | None:
    m, c = d / "metrics.json", d / "config.json"
    if not (m.exists() and c.exists()):
        return None
    met = json.loads(m.read_text(encoding="utf-8"))
    cfg = json.loads(c.read_text(encoding="utf-8"))
    secs, n_ep = [], 0
    if (d / "log.csv").exists():
        with open(d / "log.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                n_ep += 1
                secs.append(float(row["seconds"]))
    best = met.get("best_epoch", -1)
    return {"dev": met["dev"]["acc"], "test": met["test"]["acc"], "dev_ped": met["dev"]["ped"],
            "test_ped": met["test"]["ped"], "best_epoch": best, "epochs_run": n_ep, "epochs": cfg["epochs"],
            "s_per_epoch": st.mean(secs) if secs else None, "hours": met.get("train_seconds", 0) / 3600,
            "model": cfg["model"], "params": cfg.get("n_params"),
            "rising": n_ep >= cfg["epochs"] and best > 0.9 * cfg["epochs"]}


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def sweep_report():
    rows = defaultdict(dict)  # dataset -> cfg -> info
    for d in sorted(R14.glob("*/*_s0")):
        info = run_info(d)
        if info:
            rows[d.parent.name][d.name[:-3]] = info
    best = {}
    for ds in sorted(rows):
        print(f"\n### {ds}")
        base = {k: run_info(ROOT / "results" / v) for k, v in BASELINE.get(ds, {}).items()}
        for k, b in base.items():
            if b:
                print(f"CPU baseline {k}: dev {fmt(b['dev'])} test {fmt(b['test'])} (best epoch {b['best_epoch']}/{b['epochs']})")
        best[ds] = {}
        for model in ("gru", "transformer"):
            cand = {c: i for c, i in rows[ds].items() if i["model"] == model}
            if cand:
                best[ds][model] = max(cand, key=lambda c: (cand[c]["dev"], -cand[c]["dev_ped"]))
        print("| config | params | dev | test | best ep / run / max | s/epoch | hours | |")
        print("|---|---|---|---|---|---|---|---|")
        for c, i in sorted(rows[ds].items()):
            mark = " **dev-best**" if c in best[ds].values() else ""
            print(f"| {c} | {i['params'] or 0:,} | {fmt(i['dev'])} | {fmt(i['test'])} | {i['best_epoch']} / "
                  f"{i['epochs_run']} / {i['epochs']} | {fmt(i['s_per_epoch'])} | {fmt(i['hours'], 2)} |"
                  f"{' rising' if i['rising'] else ''}{mark} |")
    out = R14 / "sweep.json"
    out.write_text(json.dumps({"best": best, "rows": rows}, indent=1), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)} (dev-best configs: {best})")
    return best


def seeds_report(best: dict):
    print("\n## 14b: 5 seeds of the dev-best configs (test acc mean +- sd)")
    fam_tab = defaultdict(lambda: defaultdict(list))
    for ds, by_model in sorted(best.items()):
        for model, cfg in by_model.items():
            targets = [f"{ds[:-3]}_r{r}" for r in range(5)] if ds.endswith("_r0") else [ds]
            per_target = []
            for t in targets:
                accs = [i["test"] for s in range(5) if (i := run_info(R14 / t / f"{cfg}_s{s}"))]
                if accs:
                    per_target.append(st.mean(accs))
                if not ds.endswith("_r0") and accs:
                    sd = st.stdev(accs) if len(accs) > 1 else 0.0
                    b = run_info(ROOT / "results" / BASELINE.get(ds, {}).get(model, "-"))
                    base_txt = f"; CPU baseline {b['test']:.2f}" if b else ""
                    print(f"{ds} {model} {cfg}: {st.mean(accs):.2f} +- {sd:.2f} (n={len(accs)}){base_txt}")
            if ds.endswith("_r0") and per_target:
                fam = ds[:-3]
                bases = [b["test"] for r in range(5)
                         if (b := run_info(ROOT / "results" / f"{fam}_r{r}" / f"{model}_s0"))]
                print(f"{fam} {model} {cfg}: {st.mean(per_target):.2f} over {len(per_target)} re-splits"
                      f"{f'; CPU baseline {st.mean(bases):.2f} over {len(bases)}' if bases else ''}")


def pilot_report():
    print("| config | s/epoch (2 epochs, 4 parallel) | 200 epochs (h) |")
    print("|---|---|---|")
    for d in sorted((ROOT / "results" / "r14_pilot" / "protorom_raw").glob("*")):
        i = run_info(d)
        secs = None
        if (d / "log.csv").exists():
            with open(d / "log.csv", encoding="utf-8") as f:
                secs = [float(r["seconds"]) for r in csv.DictReader(f)]
        s = st.mean(secs) if secs else None
        print(f"| {d.name} | {fmt(s)} | {fmt(s * 200 / 3600 if s else None, 1)} |{'' if i else ' (unfinished)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        pilot_report()
        return
    best = sweep_report()
    seeds_report(best)


if __name__ == "__main__":
    main()
