# Round 14b: 5 seeds of the dev-best GRU and Transformer per dataset (plans from r14_plans.py seeds, after the sweep).
#   ssh fep "sbatch --job-name=r14b --cpus-per-task=16 --mem=64G --time=12:00:00 stcl/cluster/run.sbatch cluster/jobs/r14b.sh"
python -X utf8 scripts/r14_report.py
python -X utf8 scripts/r14_plans.py seeds
python -X utf8 scripts/run_plan.py cluster/plans/r14b_families.tsv cluster/plans/r14b_sinitic_rom.tsv cluster/plans/r14b_protorom.tsv --jobs 6 --max_hours 7
python -X utf8 scripts/r14_report.py
