# Round 14a sweep on the five List families, re-split 0 (60 small runs, 8 at a time). Resumable.
#   ssh fep "sbatch --job-name=r14a-fam --cpus-per-task=16 --mem=64G --time=12:00:00 stcl/cluster/run.sbatch cluster/jobs/r14a_families.sh"
python -X utf8 scripts/run_plan.py cluster/plans/r14a_families.tsv --jobs 8 --max_hours 10
python -X utf8 scripts/r14_report.py
