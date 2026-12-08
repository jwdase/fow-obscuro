#!/usr/bin/env bash
# Submit after successful CPU pilot and after board training releases the GPU.
#SBATCH --job-name=fow-observation-policy
#SBATCH --partition=vision-pulkitag-l40s
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --account=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=runs/observation-policy-%j.out
#SBATCH --error=runs/observation-policy-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/scratch/hcs/fow-obscuro-data}"
DATASET="$DATA_ROOT/datasets/observation-policy-v1"
OUTPUT="${POLICY_RUN:-$DATA_ROOT/runs/observation-policy-v1}"
PROVENANCE="$OUTPUT/provenance/${SLURM_JOB_ID:?}"
mkdir -p "$PROVENANCE"
git rev-parse HEAD > "$PROVENANCE/revision.txt"
git diff --binary > "$PROVENANCE/source.diff"
tar --exclude=__pycache__ -czf "$PROVENANCE/source.tar.gz" training/move_policy tests/test_move_policy.py
cp "$DATASET/dataset.json" "$DATASET/validation.json" "$PROVENANCE/"
nvidia-smi > "$PROVENANCE/gpu.txt"
"$PYTHON" -m training.move_policy.train --data "$DATASET" --out "$OUTPUT/cuda-smoke" \
  --device cuda --smoke --epochs 1 --max-train 64 --max-eval 1024
"$PYTHON" -m training.move_policy.train --data "$DATASET" --out "$OUTPUT" --device cuda
printf '%s\n' "$OUTPUT" > "$DATA_ROOT/last-policy-training.txt"
