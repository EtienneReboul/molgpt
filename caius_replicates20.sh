#!/bin/bash
# Twenty seeds of each of three training representations, train + sample + score.
#
#   mkdir -p logs/replicates checkpoints
#   EXACT=$(sbatch --parsable caius_exact_metrics.sh)
#   sbatch --dependency=afterok:$EXACT caius_replicates20.sh
#   # then, once the array has drained:
#   python3 evaluate/replicate_stats.py --tost 0.002 --out reports/replicate_tests.csv
#
# WHY n=20. Three seeds could not support the statistics the comparison needs.
# They give 2 degrees of freedom per condition, cannot be checked for normality,
# and are underpowered for the differences at issue: the randomized-vs-selected
# novelty gap of 0.0077 came out at p = 0.11 two-sided, which says "three runs
# cannot resolve this", not "there is no difference". At n = 20 the design
# resolves a one-sided difference of about 0.0005 on validity, 0.0010 on
# uniqueness and 0.0028 on novelty at 80% power -- below every observed gap --
# and leaves enough runs for Shapiro-Wilk and a Q-Q plot to say whether a t-test
# is appropriate at all.
#
# TASK MAP. 60 tasks, condition = task / 20, seed = task % 20 + 1:
#    0-19  canonical, --aug_prob 0    (the published molgpt_classic condition)
#   20-39  canonical, --aug_prob 0.5  (the randomization control)
#   40-59  selected SMILES, --aug_prob 0
#
# Seeds 1-3 of each condition were already trained and sampled; those tasks skip
# themselves once caius_exact_metrics.sh has written their sidecars, which is
# what the --dependency above is for. Without it the skip check races the job
# that creates the thing it checks for.
#
# --block_size differs by condition and must match what training prints as
# "Max len": 54 for the canonical dataset, 83 for the selected-SMILES dataset.
#
# NOVELTY REFERENCE. Every condition is scored against the SAME canonical
# training set, passed explicitly, so the three conditions are compared on
# identical ground and no run is scored against a non-canonical column.
#
# DISK. A sample CSV is ~50 MB and a checkpoint ~77 MB, so 60 of each would be
# 7.6 GB. The metrics now live in a ~1 KB sidecar, so each task deletes its
# sample and checkpoint once scored, keeping seed 1 of each condition for the
# property figures. CAIUS home is BeeGFS with no inode accounting, so this is
# about tidiness rather than quota.
#
# THROTTLE. publicgpu had 1318 jobs pending when this was written, against 5
# gpuh200 + 5 gpua100 + 4 gpuh100 nodes. %10 keeps us from monopolising the
# fast GPUs while still running ten at a time.

#SBATCH --job-name="molgpt_rep20"
#SBATCH --array=0-59%10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-04:00
#SBATCH --output=logs/replicates/r20_%A_task_%a.out
#SBATCH --error=logs/replicates/r20_%A_task_%a.err

# ============================ CONFIGURE ME ============================
#SBATCH --account=ibmp
#SBATCH --partition=publicgpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpuh200|gpua100|gpuh100"
#SBATCH --mem=64G
# ======================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/projects/molgpt}"
PYLIBS="${PYLIBS:-$PROJECT_DIR/pylibs}"
MODULE_CMD="${MODULE_CMD:-module load pytorch/2.5.1}"
GEN_SIZE="${GEN_SIZE:-300000}"
REFERENCE="${REFERENCE:-datasets/molgpt_classic.csv}"
KEEP_SAMPLE_SEED="${KEEP_SAMPLE_SEED:-1}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS_PER_CONDITION="${SEEDS_PER_CONDITION:-20}"
CONDITION=$(( TASK_ID / SEEDS_PER_CONDITION ))
SEED=$(( TASK_ID % SEEDS_PER_CONDITION + 1 ))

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

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo unknown)"

echo "host        : $(hostname)"
echo "gpu         : $GPU_NAME"
echo "task        : $TASK_ID"
echo "condition   : $TAG (aug_prob=$AUG_PROB, data=$DATA_NAME, block_size=$BLOCK_SIZE)"
echo "seed        : $SEED"
echo "run_name    : $RUN_NAME"

if [ ! -f "datasets/${DATA_NAME}.csv" ]; then
    echo "ERROR: datasets/${DATA_NAME}.csv is missing; stage it with rsync first." >&2
    exit 1
fi

# The sidecar, not the sample CSV, is what marks a task as done: the samples are
# deleted after scoring, so their absence means nothing.
if [ -f "${CSV_NAME}_metrics.json" ]; then
    echo "already done: ${CSV_NAME}_metrics.json exists, nothing to do"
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

# Record which GPU produced the run. Different architectures can differ in the
# last bits of a floating-point reduction, and SLURM assigns them arbitrarily
# across an array, so this has to be checked rather than assumed: the analysis
# reports whether GPU type is balanced across conditions.
python3 - "$CSV_NAME" "$GPU_NAME" "$TAG" "$SEED" "$AUG_PROB" "$DATA_NAME" <<'PY'
import json, os, socket, sys
csv_name, gpu, tag, seed, aug_prob, data_name = sys.argv[1:7]
path = csv_name + '_metrics.json'
with open(path) as handle:
    payload = json.load(handle)
payload.update({
    'condition': tag,
    'seed': int(seed),
    'aug_prob': float(aug_prob),
    'data_name': data_name,
    'gpu': gpu,
    'host': socket.gethostname(),
    'slurm_job': os.environ.get('SLURM_JOB_ID'),
    'slurm_array_task': os.environ.get('SLURM_ARRAY_TASK_ID'),
})
with open(path, 'w') as handle:
    json.dump(payload, handle, indent=2)
print('annotated ' + path)
PY

# The metrics are in the sidecar now, so the 50 MB of molecules and the 77 MB
# checkpoint are only worth keeping for the runs the property figures use.
rm -f "checkpoints/${RUN_NAME}.pt.last"
if [ "$SEED" != "$KEEP_SAMPLE_SEED" ]; then
    rm -f "${CSV_NAME}.csv" "checkpoints/${RUN_NAME}.pt"
    echo "cleaned sample + checkpoint for $RUN_NAME (kept only seed $KEEP_SAMPLE_SEED)"
fi

echo "task $TASK_ID complete: ${CSV_NAME}_metrics.json"
