#!/usr/bin/env bash
# Build the upload bundle for the UPB cluster (fep.grid.pub.ro), on the local machine.
#
#   bash cluster/pack.sh full   # tracked files (code, data, results with models and decode caches)
#                               # + the slim external/ the chains read  -> cluster/stcl_full.tar.gz
#   bash cluster/pack.sh code   # src/ scripts/ tests/ cluster/ + top-level files -> cluster/stcl_code.tar.gz
#   bash cluster/pack.sh paths <file or dir>...   # just those (e.g. external/acl-2023/data) -> cluster/stcl_paths.tar.gz
#
# Then:  scp cluster/stcl_<kind>.tar.gz cluster/unpack.sbatch fep:
#        ssh fep "sbatch unpack.sbatch stcl_<kind>.tar.gz"
# The cluster key allows no tar/git/python on the login node: unpacking happens in that SLURM job.
set -euo pipefail
cd "$(dirname "$0")/.."
kind="${1:-code}"
out="cluster/stcl_${kind}.tar.gz"
list="$(mktemp)"
trap 'rm -f "$list"' EXIT

case "$kind" in
  full)
    git ls-files > "$list"
    # the parts of external/ the code reads (families' source rows and published results, ProtoRom csv, WikiHan split,
    # the Kim et al. 2023 pickles of Rom-phon / Rom-orth / Hou)
    for d in external/listrec/supervised-reconstruction-paper/data \
             external/listrec/supervised-reconstruction-paper/results \
             external/dinu-emnlp2024/data \
             external/dpd/data/chinese_wikihan2022 \
             external/acl-2023/data; do
      [ -d "$d" ] && find "$d" -type f >> "$list"
    done
    ;;
  code)
    { git ls-files src scripts tests pyproject.toml requirements.txt README.md HANDOFF.md; find cluster -type f; } > "$list"
    ;;
  paths)
    shift
    [ "$#" -gt 0 ] || { echo "usage: $0 paths <file or dir>..." >&2; exit 2; }
    for d in "$@"; do find "$d" -type f; done > "$list"
    ;;
  *) echo "usage: $0 full|code|paths ..." >&2; exit 2 ;;
esac

grep -v -e '/__pycache__/' -e '\.tar\.gz$' "$list" | sort -u > "$list.f" && mv "$list.f" "$list"
tar -czf "$out" -T "$list"
echo "$out: $(wc -l < "$list") files, $(du -h "$out" | cut -f1)"
