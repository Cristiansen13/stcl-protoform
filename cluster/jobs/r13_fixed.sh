# Round 13 follow-up: the chain with the first stage fixed (no per-re-split choice on the small dev lists, which picked
# sca/all and lost the slot first stage's words), B3F thresholds; slot = the method, slot_is = in-sample CRF/PMI ablation.
# Per family the two runs are sequential (one decode cache per family); families in parallel.
#   ssh fep "sbatch --job-name=r13-fixed --cpus-per-task=16 --mem=64G --time=02:00:00 stcl/cluster/run.sbatch cluster/jobs/r13_fixed.sh"
mkdir -p results/round13_logs
python -X utf8 -c "import lingpy"
for f in purus karen bai lalo burmish; do
    ( for v in slot slot_is; do
        python -X utf8 scripts/slot_chain.py --family $f --stage1 all,$v --force_stage1 $v --select bcubed --threads 3 \
            --tag r13_fixed_$v > results/round13_logs/r13_fixed_${v}_$f.txt 2>&1
      done ) &
done
wait
grep -h "^== .*first stages" results/round13_logs/r13_fixed_*.txt
python -X utf8 scripts/analyze_round13.py --tags r13_bcubed,r13_fixed_slot,r13_fixed_slot_is --out results/round13_summary_fixed.json
