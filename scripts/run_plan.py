"""Run a plan of training runs, several at a time on one GPU; resumable across 12-hour SLURM jobs.

    python scripts/run_plan.py cluster/plans/r14a_families.tsv --jobs 6 [--dry]

A plan is a TSV: <out dir> TAB <arguments of protorec.train without --out>; '#' lines are comments.
A run whose <out>/metrics.json exists is skipped; an unfinished one (killed by the time limit) restarts
from scratch (the trainer keeps no optimizer state). Each run logs to <out>/train.log. The CPU threads of
the job are split evenly between the parallel runs (PROTOREC_THREADS / OMP_NUM_THREADS per child).
--max_hours stops launching new runs once that much wall time has passed, so that the job ends before the
SLURM limit kills a run halfway (default 11 h for a 12 h job; set it to the job's --time minus the
longest run you expect).
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_plan(path: Path) -> list[tuple[str, list[str]]]:
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out, args = line.split("\t", 1)
        runs.append((out, shlex.split(args)))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plans", nargs="+", help="plan TSV files, run in order")
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time")
    ap.add_argument("--max_hours", type=float, default=11.0)
    ap.add_argument("--dry", action="store_true", help="list what would run and exit")
    a = ap.parse_args()

    runs = [r for p in a.plans for r in read_plan(ROOT / p)]
    todo = [(o, x) for o, x in runs if not (ROOT / o / "metrics.json").exists()]
    print(f"{len(runs)} runs in the plan, {len(runs) - len(todo)} done, {len(todo)} to run, {a.jobs} at a time",
          flush=True)
    if a.dry:
        for o, x in todo:
            print(o, " ".join(x))
        return

    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    threads = max(1, cpus // a.jobs)
    env = dict(os.environ, PROTOREC_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), PYTHONPATH=os.pathsep.join(["src", "scripts"]))
    t0 = time.time()
    running: dict[subprocess.Popen, tuple[str, float, object]] = {}
    failed, finished = [], 0
    queue = list(todo)
    while queue or running:
        while queue and len(running) < a.jobs and (time.time() - t0) / 3600 < a.max_hours:
            out, args = queue.pop(0)
            (ROOT / out).mkdir(parents=True, exist_ok=True)
            log = open(ROOT / out / "train.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-X", "utf8", "-m", "protorec.train", *args, "--out", out]
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[p] = (out, time.time(), log)
            print(f"[{time.strftime('%H:%M:%S')}] start {out}", flush=True)
        if queue and not running:  # past --max_hours and nothing left running
            break
        time.sleep(5)
        for p in [p for p in running if p.poll() is not None]:
            out, ts, log = running.pop(p)
            log.close()
            mins = (time.time() - ts) / 60
            if p.returncode == 0 and (ROOT / out / "metrics.json").exists():
                finished += 1
                print(f"[{time.strftime('%H:%M:%S')}] done  {out} ({mins:.0f} min)", flush=True)
            else:
                failed.append(out)
                print(f"[{time.strftime('%H:%M:%S')}] FAIL  {out} (exit {p.returncode}, {mins:.0f} min; "
                      f"see {out}/train.log)", flush=True)
    left = len(queue)
    print(f"finished {finished}, failed {len(failed)}, not started {left} "
          f"({(time.time() - t0) / 3600:.1f} h){'; resubmit to continue' if left else ''}", flush=True)
    for o in failed:
        print("  failed:", o)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
