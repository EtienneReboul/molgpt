#!/bin/bash
# Reviewer control: MolGPT on CANONICAL MOSES with SMILES randomization ON.
#
#   sbatch caius_train_classic_aug.sh
#
# WHY this run exists. A reviewer objected that the selected-SMILES result is
# not compared against "the well-established practice of using SMILES
# randomization, which is the default in MolGPT and especially disabled here",
# and that without it we cannot separate the value of the SELECTED SMILES from
# the generic benefit of training on any beyond-canonical SMILES. This run is
# that control: same molecules, same canonical dataset, same hyper-parameters
# as molgpt_classic -- the only difference is that each training SMILES is
# re-written with a random atom ordering with probability --aug_prob.
#
# WORTH KNOWING before quoting the reviewer back: randomization is dead code in
# the released MolGPT. Upstream train/train.py hardcodes aug_prob=0 for both the
# train and the valid dataset; the aug_prob=0.5 people remember is only the
# default in SmileDataset.__init__'s signature, which train.py always overrides,
# and upstream ships no flag and no script that turns it on. Nothing was
# disabled here -- this fork exposed the knob (--aug_prob) and kept upstream's
# effective value. Until the fix that accompanies this script, --aug_prob > 0
# could not even run: train.py pre-padded every SMILES with '<' before the
# dataset saw it, so randomize_smiles() was handed a string RDKit cannot parse
# and died on the first augmented molecule with
#   AttributeError: 'NoneType' object has no attribute 'GetNumAtoms'
#
# aug_prob=0.5 is used because that is the number the reviewer means by "the
# default in MolGPT". aug_prob=0 is now verified bit-identical to the old code
# path, so molgpt_classic remains reproducible from this same tree.
#
# COST. On the L40S this was first run on, molgpt_classic took 2 h 10 m per
# epoch, ~22 h for 10 epochs (job 66735217 on the IFB core cluster, whose copy
# of this project no longer exists -- hence CAIUS). Randomization adds one RDKit
# re-write per augmented molecule in the dataloader workers, which is cheap next
# to the step itself. publicgpu caps at 1 day, which 10 epochs may not fit, so
# this is written to be resumable and submitted as a chain -- see RESUMING.
#
# RESUMING. --resume picks up from checkpoints/<run_name>.pt.last, which is
# written after EVERY epoch. Resuming from the best-model checkpoint instead
# would be wrong here: it only moves when validation loss improves, so a chain
# of jobs could re-run the same non-improving epochs forever and never reach
# max_epochs. Submit the chain with:
#
#   jid=$(sbatch --parsable caius_train_classic_aug.sh)
#   for i in 1 2; do jid=$(sbatch --parsable --dependency=afterany:$jid caius_train_classic_aug.sh); done
#
# Each link is a no-op once the run has finished all 10 epochs, so over-chaining
# costs nothing but a few seconds of queue time.
#
# The log paths are flat on purpose. SLURM opens --output/--error BEFORE the job
# script runs, so a subdirectory the script itself creates does not yet exist
# and the job dies instantly with exit code 53. logs/ is created by the rsync
# that stages this project, and again below for a local run.

#SBATCH --job-name="molgpt_aug"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/molgpt_classic_aug_%j.out
#SBATCH --error=logs/molgpt_classic_aug_%j.err

# ============================ CONFIGURE ME ============================
#SBATCH --account=ibmp
#SBATCH --partition=publicgpu
#SBATCH --gres=gpu:1
#
# publicgpu spans everything from P100s to H200s and the GPU is not selectable
# by name, only by node feature. A P100 would not finish 10 epochs inside the
# 1-day limit, so the run is restricted to the two generations that will.
#SBATCH --constraint="gpuh200|gpua100"
#
# A fixed request rather than --mem=0: these are multi-GPU nodes, and claiming a
# whole node's memory for a single-GPU job blocks the other GPUs for everyone.
# The dataset is ~1.6 M short strings held as Python objects in each of the 10
# dataloader workers, which is what the 64 G is for.
#SBATCH --mem=64G
# ======================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/projects/molgpt}"
PYLIBS="${PYLIBS:-$PROJECT_DIR/pylibs}"
MODULE_CMD="${MODULE_CMD:-module load pytorch/2.5.1}"
RUN_NAME="${RUN_NAME:-molgpt_classic_aug}"
DATA_NAME="${DATA_NAME:-molgpt_classic}"
AUG_PROB="${AUG_PROB:-0.5}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"

cd "$PROJECT_DIR"
mkdir -p logs checkpoints

# `module` is a shell function from /etc/profile, absent in sbatch's non-login
# shell, so the modules init is sourced before using it.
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

# torch comes from the module; rdkit, pandas and tqdm from pylibs, installed
# with `pip install --target` rather than as a conda env because this account is
# tight on inodes (7.5 k files here against ~78 k for a conda env). numpy is
# pinned there to the version the module's torch was built against, since
# PYTHONPATH lands ahead of the module's own site-packages.
export PYTHONPATH="$PROJECT_DIR:$PYLIBS${PYTHONPATH:+:$PYTHONPATH}"

echo "host        : $(hostname)"
echo "gpu         : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo none)"
echo "run_name    : $RUN_NAME"
echo "data_name   : $DATA_NAME"
echo "aug_prob    : $AUG_PROB"
echo "max_epochs  : $MAX_EPOCHS"
echo "workers     : ${SLURM_CPUS_PER_TASK:-?}"

python3 -c "import torch, rdkit, pandas; print('env OK:', torch.__version__, rdkit.__version__, pandas.__version__)"

if [ ! -f "datasets/${DATA_NAME}.csv" ]; then
    echo "ERROR: datasets/${DATA_NAME}.csv is missing. Stage it with:" >&2
    echo "  rsync -a datasets/${DATA_NAME}.csv caius:projects/molgpt/datasets/" >&2
    exit 1
fi

# --resume is unconditional: it is a no-op on the first submission (no
# checkpoint yet) and is what makes the chained links pick up where the
# previous one was cut off.
python3 train/train.py \
    --run_name "$RUN_NAME" \
    --data_name "$DATA_NAME" \
    --tokenization_mode classic \
    --aug_prob "$AUG_PROB" \
    --max_epochs "$MAX_EPOCHS" \
    --resume

echo "training step complete for $RUN_NAME"
