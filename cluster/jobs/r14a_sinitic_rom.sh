# Round 14a sweep on WikiHan, Rom-phon, Rom-orth, Hou (48 runs, 4 at a time). Resumable: resubmit until "not started 0".
#   ssh fep "sbatch --job-name=r14a-sin --cpus-per-task=16 --mem=64G --time=12:00:00 stcl/cluster/run.sbatch cluster/jobs/r14a_sinitic_rom.sh"
python -X utf8 scripts/run_plan.py cluster/plans/r14a_sinitic_rom.tsv --jobs 4 --max_hours 9
