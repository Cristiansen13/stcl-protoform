#!/usr/bin/env bash
# Equal wall-clock budget for the ProtoRom GRU variants: at the deadline, stop the trainings that are
# still running and evaluate their best checkpoints (beam 5) so that every variant gets the same CPU time.
#   bash scripts/stop_and_eval.sh 0600
cd "$(dirname "$0")/.."
DEADLINE=${1:-0600}
export PYTHONIOENCODING=utf-8 PYTHONPATH=src OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 PROTOREC_THREADS=5
log() { echo "[$(date +%H:%M:%S)] $*"; }
until [ "$(date +%H%M)" -ge "$DEADLINE" ]; do sleep 60; done
log "deadline reached: stopping running variants"
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'protorec.train --model gru --seed 0 --epochs 20' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" 2>/dev/null
sleep 5
G="--model gru --hidden 128 --layers 1 --dropout 0.2 --beam 5 --alpha 0"
evalrun() { out=$1; ds=$2
  if [ -f $out/metrics.json ]; then log "$out finished on its own"; return; fi
  log "evaluating best checkpoint of $out"
  python -X utf8 -m protorec.train --dataset $ds $G --out $out --eval_only > results/logs/$(echo $out | sed 's#results/##; s#/#_#g')_eval.log 2>&1
  if [ -f $out/metrics_beam5_alpha0.json ]; then
    python -X utf8 - "$out" <<'EOF'
import json, sys, csv
out = sys.argv[1]
m = json.load(open(f"{out}/metrics_beam5_alpha0.json", encoding="utf-8"))
rows = list(csv.DictReader(open(f"{out}/log.csv", encoding="utf-8")))
best = min(rows, key=lambda r: float(r["dev_ped"]))
m["best_epoch"] = int(best["epoch"]); m["epochs_run"] = len(rows); m["stopped_at_deadline"] = True
m["train_seconds"] = sum(float(r["seconds"]) for r in rows)
cfg = json.load(open(f"{out}/config.json", encoding="utf-8")); m["n_params"] = cfg["n_params"]
json.dump(m, open(f"{out}/metrics.json", "w", encoding="utf-8"), indent=1)
import shutil
for sp in ("dev", "test"):
    shutil.copy(f"{out}/predictions_{sp}_beam5_alpha0.jsonl", f"{out}/predictions_{sp}.jsonl")
print("wrote", f"{out}/metrics.json", "best epoch", m["best_epoch"], "of", m["epochs_run"], "test acc", round(m["test"]["acc"], 2))
EOF
  fi
  rm -f $out/RUNNING
}
evalrun results/protorom/gru_b32_s0 protorom &
evalrun results/protorom_raw/gru_b32_s0 protorom_raw &
wait
evalrun results/protorom/gru_single_s0 protorom &
evalrun results/protorom_raw/gru_all_s0 protorom_raw &
wait
log "stop-eval done"
