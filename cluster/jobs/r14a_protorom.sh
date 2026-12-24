# Round 14a sweep on ProtoRom (12 runs, 4 at a time). Resumable: resubmit until "not started 0".
#   ssh fep "sbatch --job-name=r14a-rom --cpus-per-task=16 --mem=64G --time=12:00:00 stcl/cluster/run.sbatch cluster/jobs/r14a_protorom.sh"
# --max_hours: no run starts after 6 h, so that one started then still ends inside the 12-h limit (set from the pilot).
python -X utf8 scripts/run_plan.py cluster/plans/r14a_protorom.tsv --jobs 4 --max_hours 6
