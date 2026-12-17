#!/bin/bash
# Sample 300k molecules from the randomization control and score them, using the
# same pipeline as the three runs already in the paper.
#
#   sbatch --dependency=afterok:<train_job_id> caius_generate_classic_aug.sh
#
# --block_size and --vocab_size must match what training printed ("Max len: 54",
# "data has 1577201 smiles, 94 unique characters"). They are identical to
# molgpt_classic's: this control trains on the same canonical dataset, and the
# randomization guard in SmileDataset.randomize() rejects any re-write that
# would not fit in block_size, so the geometry is unchanged. That is deliberate
# -- same positions and same vocabulary means the comparison is about the
# training representation and nothing else.
#
# No --novelty_reference here. This dataset's 'smiles' column is already
# canonical, so the default (canonicalise the training split) is correct. The
# block and selection runs DO need it, because novelty is a string comparison
# against the training set and their columns are not canonical -- which is how
# the reported novelty of exactly 1.000 for both of them came about:
#
#   run                reported   recomputed vs canonical train
#   classic              0.792      0.792
#   block                1.000      0.898
#   smiles_selection     1.000      0.859
#
# Sampling 300k on the L40S took well under the 4 h those jobs asked for; 8 h
# here is slack for a busier card and for the per-molecule QED/SA/logP/TPSA
# pass, which is single-threaded RDKit over ~300k molecules.

#SBATCH --job-name="molgpt_aug_gen"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-08:00
#SBATCH --output=logs/gen_classic_aug_%j.out
#SBATCH --error=logs/gen_classic_aug_%j.err

# ============================ CONFIGURE ME ============================
#SBATCH --account=ibmp
#SBATCH --partition=publicgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpuh200|gpua100"
#SBATCH --mem=64G
# ======================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/projects/molgpt}"
PYLIBS="${PYLIBS:-$PROJECT_DIR/pylibs}"
MODULE_CMD="${MODULE_CMD:-module load pytorch/2.5.1}"
RUN_NAME="${RUN_NAME:-molgpt_classic_aug}"
DATA_NAME="${DATA_NAME:-molgpt_classic}"
GEN_SIZE="${GEN_SIZE:-300000}"
BLOCK_SIZE="${BLOCK_SIZE:-54}"
VOCAB_SIZE="${VOCAB_SIZE:-94}"

cd "$PROJECT_DIR"
mkdir -p logs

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

echo "host        : $(hostname)"
echo "gpu         : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo none)"
echo "checkpoint  : checkpoints/${RUN_NAME}.pt"
echo "gen_size    : $GEN_SIZE"

# The best-validation-loss checkpoint, which is what the other three runs were
# sampled from. checkpoints/<run>.pt.last is the resume file, not a model to
# sample from, and is deliberately not used here.
if [ ! -f "checkpoints/${RUN_NAME}.pt" ]; then
    echo "ERROR: no checkpoint at checkpoints/${RUN_NAME}.pt -- has training finished?" >&2
    exit 1
fi

python3 generate/generate.py \
    --model_weight "checkpoints/${RUN_NAME}.pt" \
    --data_name "datasets/${DATA_NAME}" \
    --csv_name "gen_classic_aug_${GEN_SIZE}" \
    --tokenization_mode classic \
    --gen_size "$GEN_SIZE" \
    --batch_size 512 \
    --vocab_size "$VOCAB_SIZE" \
    --block_size "$BLOCK_SIZE"

echo "generation complete: gen_classic_aug_${GEN_SIZE}.csv"
