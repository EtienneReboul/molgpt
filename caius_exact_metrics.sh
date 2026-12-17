#!/bin/bash
# Full-precision metrics for sample CSVs generated before generate.py stopped
# rounding them. CPU only -- this is RDKit canonicalisation, no GPU involved.
#
#   mkdir -p logs/replicates && sbatch caius_exact_metrics.sh
#
# The n=20 array depends on this job: it skips any task whose _metrics.json
# already exists, so the three seeds already trained are only reused if their
# sidecars are in place before the array starts checking.

#SBATCH --job-name="molgpt_exact"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00
#SBATCH --account=ibmp
#SBATCH --partition=public
#SBATCH --output=logs/replicates/exact_%j.out
#SBATCH --error=logs/replicates/exact_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/projects/molgpt}"
PYLIBS="${PYLIBS:-$PROJECT_DIR/pylibs}"
MODULE_CMD="${MODULE_CMD:-module load pytorch/2.5.1}"

cd "$PROJECT_DIR"

if ! command -v module >/dev/null 2>&1; then
    for _init in "${MODULESHOME:-}/init/bash" /usr/local/Modules/latest/init/bash; do
        if [ -r "$_init" ]; then
            # shellcheck disable=SC1091
            source "$_init"
            break
        fi
    done
fi

# shellcheck disable=SC2086
eval "$MODULE_CMD"
export PYTHONPATH="$PROJECT_DIR:$PYLIBS${PYTHONPATH:+:$PYTHONPATH}"

echo "host: $(hostname)"
python3 evaluate/exact_metrics.py 'gen_rep_*.csv' \
    --reference datasets/molgpt_classic.csv \
    --gen_size 300000 --batch_size 512

echo "exact metrics done"
ls -la gen_rep_*_metrics.json
