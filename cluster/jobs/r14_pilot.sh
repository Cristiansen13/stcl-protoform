# Round 14 pilot: 2 epochs of each sweep config on ProtoRom, 4 at a time (seconds per epoch -> the sweep's time budget).
#   ssh fep "sbatch --job-name=r14-pilot --time=01:30:00 stcl/cluster/run.sbatch cluster/jobs/r14_pilot.sh"
python -X utf8 scripts/run_plan.py cluster/plans/r14_pilot.tsv --jobs 4 --max_hours 1
python -X utf8 scripts/r14_report.py --pilot
