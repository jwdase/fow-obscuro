#!/usr/bin/env bash
#SBATCH --job-name=fow-diverse-history
#SBATCH --partition=vision-pulkitag-l40s
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --account=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=runs/diverse-history-%j.out
#SBATCH --error=runs/diverse-history-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/scratch/hcs/fow-obscuro-data}"
DATASET="${BELIEF_DATASET:-$DATA_ROOT/datasets/diverse60k-v1}"
# Stable directory allows an interrupted allocation to resume completed epochs.
OUTPUT="${BELIEF_RUN:-$DATA_ROOT/runs/diverse-history-v1}"
PROVENANCE="$OUTPUT/provenance/${SLURM_JOB_ID:?}"
mkdir -p "$PROVENANCE"
git rev-parse HEAD > "$PROVENANCE/revision.txt"
git diff --binary > "$PROVENANCE/source.diff"
tar --exclude=__pycache__ -czf "$PROVENANCE/source.tar.gz" training/board_belief tests/test_board_belief*.py
cp "$DATASET/config.json" "$DATASET/validation.json" "$PROVENANCE/"
nvidia-smi > "$PROVENANCE/gpu.txt"
"$PYTHON" -m unittest discover -s tests -p 'test_board_belief*.py' -v
"$PYTHON" -m training.board_belief.check_gpu
"$PYTHON" -m training.board_belief.ablation --data "$DATASET" --out "$OUTPUT" \
  --device cuda --modes full-history --seeds 17 --epochs 20 --patience 4 \
  --batch-size 32 --train-candidates 256 --lr 0.0003 --threads 4 --log-every 200
printf '%s\n' "$OUTPUT" > "$DATA_ROOT/last-diverse-training.txt"
