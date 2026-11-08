"""Run the whole pipeline on the List, Forkel & Hill (2022) families (Bai, Burmish, Karen, Lalo, Purus):
for every random re-split <name>_r<k> the classical systems (copy baselines, alignment majority, CRF
ensemble), an augmented GRU and an augmented Transformer (the round-2 recipe), test-time augmentation,
the GRU+Transformer decoding ensemble and CRF-consistency re-ranking.  One re-split is one sequential
pipeline; several pipelines run in parallel worker threads with a fixed number of CPU threads each.

    python scripts/run_families.py --runs 5 --workers 3 --threads 4
    python scripts/analyze_families.py          # aggregate -> results/families/summary.json, paper table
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
sys.path.insert(0, str(ROOT / "src"))
from protorec.data import LISTREC  # noqa: E402


def sh(cmd: list[str], log, env):
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"[exit {p.returncode}]\n")
    log.flush()
    return p.returncode


def pipeline(name: str, r: int, a):
    d = f"{name}_r{r}"
    res = ROOT / "results" / d
    res.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads),
                        "PROTOREC_THREADS": str(a.threads), "PYTHONPATH": str(ROOT / "src")}
    py = [sys.executable, "-X", "utf8"]
    t0 = time.time()
    with open(res / "pipeline_log.txt", "a", encoding="utf-8") as log:
        if not (res / "classic" / "metrics.json").exists():
            sh(py + ["scripts/run_classic.py", "--dataset", d, "--skip", "knn,logreg"], log, env)
        common = ["--dataset", d, "--epochs", str(a.epochs), "--patience", str(a.patience), "--batch", "16",
                  "--beam", "5", "--augment", "0.3", "--seed", "0"]
        if not (res / "gru_s0" / "metrics.json").exists():
            sh(py + ["-m", "protorec.train", "--model", "gru", "--out", f"results/{d}/gru_s0", "--hidden", "128",
                     "--d_model", "128", "--layers", "1", "--dropout", "0.3", "--lr", "2e-3"] + common, log, env)
        if not (res / "transformer_s0" / "metrics.json").exists():
            sh(py + ["-m", "protorec.train", "--model", "transformer", "--out", f"results/{d}/transformer_s0",
                     "--d_model", "128", "--layers", "2", "--ff", "256", "--dropout", "0.2", "--lr", "2e-3"] + common,
               log, env)
        if not (res / "gru_tta" / "metrics_tta.json").exists():
            sh(py + ["scripts/ensemble_decode.py", "--runs", f"results/{d}/gru_s0", "--out", f"results/{d}/gru_tta",
                     "--dataset", d, "--orders", "5"], log, env)
        if not (res / "ens2" / "metrics_tta.json").exists():
            sh(py + ["scripts/ensemble_decode.py", "--runs", f"results/{d}/gru_s0,results/{d}/transformer_s0",
                     "--out", f"results/{d}/ens2", "--dataset", d, "--orders", "5"], log, env)
        for run in ("gru_tta", "ens2"):
            if (res / run / "predictions_test_tta.jsonl").exists() and not (res / run / "rerank_crf_tta.json").exists():
                sh(py + ["scripts/rerank_crf.py", "--dataset", d, "--run", f"results/{d}/{run}",
                         "--crf", f"results/{d}/classic/crf.pkl", "--suffix", "_tta", "--n_cands", "10"], log, env)
    print(f"{d}: done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(LISTREC))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    a = ap.parse_args()
    jobs = [(name, r) for name in a.datasets.split(",") for r in range(a.runs)]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: pipeline(j[0], j[1], a), jobs))


if __name__ == "__main__":
    main()
