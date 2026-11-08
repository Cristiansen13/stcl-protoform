#!/usr/bin/env bash
# Tune the CRF on ProtoRom-all5, then run all classical systems on every dataset with the tuned config.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
python -X utf8 scripts/run_classic.py --dataset protorom_all5 --tune --max_iter 80
CFG=$(python -X utf8 -c "import json;c=json.load(open('results/protorom_all5/classic/metrics.json',encoding='utf-8'))['crf']['config'];print(c['window'],c['c1'],c['c2'])")
set -- $CFG
echo "[$(date +%H:%M:%S)] tuned CRF config: window=$1 c1=$2 c2=$3"
for ds in protorom wikihan romphon romorth hou protorom_raw protorom_nodia; do
  echo "[$(date +%H:%M:%S)] classic on $ds"
  python -X utf8 scripts/run_classic.py --dataset $ds --window $1 --c1 $2 --c2 $3 --max_iter 80
done
echo "[$(date +%H:%M:%S)] classic chain done"
