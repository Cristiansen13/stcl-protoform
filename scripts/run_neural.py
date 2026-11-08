"""Run a queue of neural training jobs in parallel worker processes.

Each job is a list of CLI arguments for ``protorec.train``.  Workers are
limited to a fixed number of CPU threads so that several small models train
concurrently without fighting for cores.

    python scripts/run_neural.py --jobs main --workers 3 --threads 4
    python scripts/run_neural.py --jobs tune
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Job lists
# --------------------------------------------------------------------------- #
def tune_jobs():
    """Small random/grid search on WikiHan (cheap) for both architectures."""
    jobs = []
    grid_t = [
        dict(d_model=128, layers=3, ff=256, dropout=0.2, lr=1e-3, label_smoothing=0.0, batch=64),
        dict(d_model=128, layers=3, ff=256, dropout=0.2, lr=1e-3, label_smoothing=0.1, batch=64),
        dict(d_model=128, layers=2, ff=256, dropout=0.1, lr=2e-3, label_smoothing=0.0, batch=64),
        dict(d_model=192, layers=3, ff=384, dropout=0.3, lr=1e-3, label_smoothing=0.1, batch=64),
    ]
    for i, g in enumerate(grid_t):
        args = ["--dataset", "wikihan", "--model", "transformer", "--epochs", "20", "--patience", "5", "--beam", "1",
                "--out", f"results/tuning/wikihan/transformer_{i}"]
        for k, v in g.items():
            args += [f"--{k}", str(v)]
        jobs.append(args)
    grid_g = [
        dict(hidden=256, layers=1, dropout=0.2, lr=1e-3, batch=64),
        dict(hidden=128, layers=1, dropout=0.2, lr=2e-3, batch=64),
        dict(hidden=384, layers=1, dropout=0.3, lr=5e-4, batch=64),
    ]
    for i, g in enumerate(grid_g):
        args = ["--dataset", "wikihan", "--model", "gru", "--epochs", "20", "--patience", "5", "--beam", "1",
                "--out", f"results/tuning/wikihan/gru_{i}"]
        for k, v in g.items():
            args += [f"--{k}", str(v)]
        jobs.append(args)
    return jobs


def main_jobs(t_cfg: dict, g_cfg: dict):
    """Main experiment matrix. t_cfg/g_cfg: tuned hyper-parameters."""
    def t(dataset, seed, extra=(), epochs=60, patience=10, tag=None):
        out = f"results/{dataset}/transformer{tag or ''}_s{seed}"
        a = ["--dataset", dataset, "--model", "transformer", "--seed", str(seed), "--epochs", str(epochs),
             "--patience", str(patience), "--out", out]
        for k, v in t_cfg.items():
            a += [f"--{k}", str(v)]
        return a + list(extra)   # job-specific options override the tuned config

    def g(dataset, seed, extra=(), epochs=60, patience=10, tag=None):
        out = f"results/{dataset}/gru{tag or ''}_s{seed}"
        a = ["--dataset", dataset, "--model", "gru", "--seed", str(seed), "--epochs", str(epochs),
             "--patience", str(patience), "--out", out]
        for k, v in g_cfg.items():
            a += [f"--{k}", str(v)]
        return a + list(extra)

    small = ["--batch", "16"]   # small datasets: smaller batches = more updates per epoch
    jobs = [
        # ---- ProtoRom main run (20 epochs, early stopping) -- launched first
        t("protorom", 0, ["--ablate"], epochs=20, patience=5),
        # ---- cheap datasets first so that results are available early
        t("wikihan", 0, ["--ablate"], epochs=40, patience=8),
        g("wikihan", 0, ["--ablate"], epochs=40, patience=8),
        t("wikihan", 0, ["--phon"], epochs=40, patience=8, tag="_phon"),
        t("romphon", 0, ["--ablate"], epochs=40, patience=8),
        g("romphon", 0, epochs=40, patience=8),
        # ---- ProtoRom: GRU and the preprocessing / embedding variants (12 epochs: same budget for all variants)
        g("protorom", 0, ["--ablate"], epochs=12, patience=4),
        t("protorom", 0, ["--phon"], epochs=12, patience=4, tag="_phon"),
        t("protorom_raw", 0, epochs=12, patience=4), t("protorom_nodia", 0, epochs=12, patience=4),
        t("protorom", 0, epochs=12, patience=4, tag="_12ep"),   # equal-budget reference for the variants
        # ---- small datasets with more updates per epoch
        t("romphon", 0, ["--phon"] + small, epochs=60, patience=10, tag="_phon"),
        t("romorth", 0, small, epochs=60, patience=10),
        t("protorom_all5", 0, small, epochs=150, patience=25), g("protorom_all5", 0, small, epochs=150, patience=25),
        t("hou", 0, small, epochs=150, patience=25),
        # ---- phon GRU on WikiHan (embedding comparison for the recurrent model)
        g("wikihan", 0, ["--phon"], epochs=40, patience=8, tag="_phon"),
        # ---- second seeds if time permits
        t("wikihan", 1, epochs=40, patience=8), g("wikihan", 1, epochs=40, patience=8),
    ]
    return jobs


def run_job(args, threads, log_dir):
    env = os.environ | {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
                        "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8",
                        "PROTOREC_THREADS": str(threads)}
    out_idx = args.index("--out") + 1
    name = args[out_idx].replace("/", "_").replace("results_", "")
    log = log_dir / f"{name}.log"
    if (Path(args[out_idx]) / "metrics.json").exists():
        return name, "skipped (done)", 0.0
    lock = Path(args[out_idx]) / "RUNNING"
    if lock.exists():  # another runner is training this configuration right now
        return name, "skipped (running elsewhere)", 0.0
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, "-X", "utf8", "-m", "protorec.train"] + args, cwd=ROOT, env=env,
                           stdout=f, stderr=subprocess.STDOUT)
    lock.unlink(missing_ok=True)
    return name, f"exit {p.returncode}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="main", choices=["main", "tune"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="", help="substring filter on the output path")
    ap.add_argument("--t_cfg", default="{}", help="JSON of tuned transformer hyper-parameters")
    ap.add_argument("--g_cfg", default="{}", help="JSON of tuned GRU hyper-parameters")
    a = ap.parse_args()
    import json
    jobs = tune_jobs() if a.jobs == "tune" else main_jobs(json.loads(a.t_cfg), json.loads(a.g_cfg))
    if a.only:
        jobs = [j for j in jobs if a.only in j[j.index("--out") + 1]]
    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs, {a.workers} workers x {a.threads} threads", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for name, status, secs in ex.map(lambda j: run_job(j, a.threads, log_dir), jobs):
            print(f"[{time.strftime('%H:%M:%S')}] {name}: {status} ({secs / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
