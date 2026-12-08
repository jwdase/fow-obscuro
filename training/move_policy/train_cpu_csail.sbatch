#!/usr/bin/env bash
#SBATCH --job-name=fow-observation-policy
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=runs/observation-policy-cpu-%j.out
#SBATCH --error=runs/observation-policy-cpu-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/scratch/hcs/fow-obscuro-data}"
DATASET="$DATA_ROOT/datasets/observation-policy-v1"
OUTPUT="${POLICY_RUN:-$DATA_ROOT/runs/observation-policy-cpu-v1}"
PROVENANCE="$OUTPUT/provenance/${SLURM_JOB_ID:?}"
mkdir -p "$PROVENANCE"
git rev-parse HEAD > "$PROVENANCE/revision.txt"
git diff --binary > "$PROVENANCE/source.diff"
tar --exclude=__pycache__ -czf "$PROVENANCE/source.tar.gz" training/move_policy tests/test_move_policy.py
cp "$DATASET/dataset.json" "$DATASET/validation.json" "$PROVENANCE/"
"$PYTHON" -m training.move_policy.train --data "$DATASET" --out "$OUTPUT" --device cpu
printf '%s\n' "$OUTPUT" > "$DATA_ROOT/last-policy-training.txt"
