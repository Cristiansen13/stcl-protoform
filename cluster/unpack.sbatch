#!/bin/bash
# Unpack an upload bundle into ~/stcl (CPU job: the login node may not run tar).
#   ssh fep "sbatch unpack.sbatch stcl_full.tar.gz"
#SBATCH --job-name=stcl-unpack
#SBATCH --partition=haswell
#SBATCH --cpus-per-task=1
#SBATCH --mem=1700M
#SBATCH --time=00:30:00
#SBATCH --output=stcl-unpack-%j.out
set -euo pipefail
bundle="${1:?bundle name}"
cd "$HOME"
mkdir -p stcl
tar -xzf "$bundle" -C stcl
# shell and sbatch scripts must have LF endings on Linux
find stcl/cluster stcl/scripts -type f \( -name '*.sh' -o -name '*.sbatch' \) -exec sed -i 's/\r$//' {} +
rm -f "$bundle"
du -sh stcl
du -sh "$HOME" 2>/dev/null || true  # unreadable dirs make du exit 1
echo "=== unpacked $bundle into ~/stcl ==="
