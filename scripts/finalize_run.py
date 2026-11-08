"""Turn the beam-decoded evaluation of a stopped run (metrics_beam5_alpha0.json, produced by
`protorec.train --eval_only`) into the standard metrics.json / predictions files.

    python scripts/finalize_run.py results/hou/gru_s0
"""
import csv
import json
import shutil
import sys

out = sys.argv[1]
m = json.load(open(f"{out}/metrics_beam5_alpha0.json", encoding="utf-8"))
rows = list(csv.DictReader(open(f"{out}/log.csv", encoding="utf-8")))
best = min(rows, key=lambda r: float(r["dev_ped"]))
m["best_epoch"] = int(best["epoch"])
m["epochs_run"] = len(rows)
m["stopped_at_deadline"] = True
m["train_seconds"] = sum(float(r["seconds"]) for r in rows)
m["n_params"] = json.load(open(f"{out}/config.json", encoding="utf-8"))["n_params"]
json.dump(m, open(f"{out}/metrics.json", "w", encoding="utf-8"), indent=1)
for sp in ("dev", "test"):
    shutil.copy(f"{out}/predictions_{sp}_beam5_alpha0.jsonl", f"{out}/predictions_{sp}.jsonl")
print("finalised", out, "best epoch", m["best_epoch"], "of", m["epochs_run"], "test acc", round(m["test"]["acc"], 2))
