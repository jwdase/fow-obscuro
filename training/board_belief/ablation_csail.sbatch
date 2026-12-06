#!/usr/bin/env bash
# Submit with an afterok dependency and BELIEF_DATASET set to the frozen shards.
#SBATCH --job-name=fow-history-ablation
#SBATCH --partition=vision-pulkitag-l40s
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --account=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=runs/history-ablation-%j.out
#SBATCH --error=runs/history-ablation-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/pulkitag/misc/hcs/fow-obscuro-data}"
OUTPUT="$DATA_ROOT/runs/history-ablation-${SLURM_JOB_ID}"
mkdir -p "$OUTPUT"
git rev-parse HEAD > "$OUTPUT/revision.txt"
git diff --binary > "$OUTPUT/source.diff"
tar --exclude=__pycache__ -czf "$OUTPUT/source.tar.gz" training/board_belief tests/test_board_belief_stream.py
nvidia-smi > "$OUTPUT/gpu.txt"
"$PYTHON" -m training.board_belief.check_gpu
"$PYTHON" -m training.board_belief.ablation --data "${BELIEF_DATASET:?}" \
  --out "$OUTPUT" --device cuda --seeds 17 31 47 --epochs 10 \
  --batch-size 8 --train-candidates 256 --threads 4
printf '%s\n' "$OUTPUT" > "$DATA_ROOT/last-history-ablation.txt"
