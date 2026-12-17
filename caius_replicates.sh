#!/bin/bash
# Three seeds of each of three training representations, train + sample + score.
#
#   mkdir -p logs/replicates && sbatch caius_replicates.sh
#   # then, once every task is COMPLETED:
#   python3 evaluate/summarize_replicates.py
#
# WHY. The single-run comparison leaves the selected SMILES ahead of randomized
# canonical SMILES by ~0.003 uniqueness and ~0.005 novelty. With 300k samples
# the SAMPLING error on those is ~0.0006, so the numbers look separated -- but
# there is one training run per condition, and run-to-run variance is not
# measured by sampling more molecules from the same model. Three seeds per
# condition give the spread that decides whether that edge is real. This only
# became affordable when the runs moved to an H200: 10 epochs took 2 h 10 m per
# epoch on the L40S the published runs used, and takes ~13 min in total here.
#
# TASK MAP. 9 tasks, condition = task / 3, seed = task % 3 + 1:
#   0-2  canonical, --aug_prob 0    (the published molgpt_classic condition)
#   3-5  canonical, --aug_prob 0.5  (the reviewer's randomization control)
#   6-8  selected SMILES, --aug_prob 0
#
# --block_size differs by condition and must match what training prints as
# "Max len": 54 for the canonical dataset, 83 for the selected-SMILES dataset,
# whose explicit-bond notation needs more tokens for the same molecules. Getting
# this wrong does not fail quietly -- generate.py dies on a pos_emb size
# mismatch -- but it does waste the training.
#
# NOVELTY REFERENCE. Every condition is scored against the SAME canonical
# training set, passed explicitly. Letting each run default to its own dataset
# would score the selected-SMILES runs against a non-canonical column, which is
# the bug that made the published novelty for that condition exactly 1.000.
# Using one shared reference also means the three conditions are compared on
# identical ground, which is the whole point of the exercise.
#
# The log paths are flat on purpose. SLURM opens --output/--error BEFORE the job
# script runs, so logs/replicates must exist before the first submission.

#SBATCH --job-name="molgpt_rep"
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-02:00
#SBATCH --output=logs/replicates/job_%A_task_%a.out
#SBATCH --error=logs/replicates/job_%A_task_%a.err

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
GEN_SIZE="${GEN_SIZE:-300000}"
REFERENCE="${REFERENCE:-datasets/molgpt_classic.csv}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CONDITION=$(( TASK_ID / 3 ))
SEED=$(( TASK_ID % 3 + 1 ))

case "$CONDITION" in
    0) DATA_NAME=molgpt_classic;          AUG_PROB=0.0; BLOCK_SIZE=54; TAG=canonical ;;
    1) DATA_NAME=molgpt_classic;          AUG_PROB=0.5; BLOCK_SIZE=54; TAG=randomized ;;
    2) DATA_NAME=molgpt_smiles_selection; AUG_PROB=0.0; BLOCK_SIZE=83; TAG=selected ;;
    *) echo "ERROR: no condition for task $TASK_ID" >&2; exit 1 ;;
esac

RUN_NAME="rep_${TAG}_s${SEED}"
CSV_NAME="gen_rep_${TAG}_s${SEED}"

cd "$PROJECT_DIR"
mkdir -p logs/replicates checkpoints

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
echo "task        : $TASK_ID"
echo "condition   : $TAG (aug_prob=$AUG_PROB, data=$DATA_NAME, block_size=$BLOCK_SIZE)"
echo "seed        : $SEED"
echo "run_name    : $RUN_NAME"

if [ ! -f "datasets/${DATA_NAME}.csv" ]; then
    echo "ERROR: datasets/${DATA_NAME}.csv is missing; stage it with rsync first." >&2
    exit 1
fi

# An existing sample file means this task already ran: skip it, so a partially
# failed array can be resubmitted with sbatch --array=<ids> without redoing work.
if [ -f "${CSV_NAME}.csv" ]; then
    echo "already done: ${CSV_NAME}.csv exists, nothing to do"
    exit 0
fi

python3 train/train.py \
    --run_name "$RUN_NAME" \
    --data_name "$DATA_NAME" \
    --tokenization_mode classic \
    --aug_prob "$AUG_PROB" \
    --seed "$SEED" \
    --max_epochs 10 \
    --resume

python3 generate/generate.py \
    --model_weight "checkpoints/${RUN_NAME}.pt" \
    --data_name "datasets/${DATA_NAME}" \
    --csv_name "$CSV_NAME" \
    --tokenization_mode classic \
    --gen_size "$GEN_SIZE" \
    --batch_size 512 \
    --vocab_size 94 \
    --block_size "$BLOCK_SIZE" \
    --novelty_reference "$REFERENCE"

# The resume checkpoint is only useful while the run is unfinished, and these
# are 77 MB each across 9 tasks on an inode- and space-constrained home.
rm -f "checkpoints/${RUN_NAME}.pt.last"

echo "task $TASK_ID complete: ${CSV_NAME}.csv"
