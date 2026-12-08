#!/usr/bin/env bash
#SBATCH --job-name=fow-policy-pilot
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=runs/policy-pilot-%j.out
#SBATCH --error=runs/policy-pilot-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/scratch/hcs/fow-obscuro-data}"
OUTPUT="$DATA_ROOT/datasets/observation-policy-v1"
PROVENANCE="$OUTPUT/provenance/${SLURM_JOB_ID:?}"
mkdir -p "$PROVENANCE"
git rev-parse HEAD > "$PROVENANCE/revision.txt"
git diff --binary > "$PROVENANCE/source.diff"
tar --exclude=__pycache__ -czf "$PROVENANCE/source.tar.gz" training/move_policy tests/test_move_policy.py
"$PYTHON" -m unittest discover -s tests -p 'test_move_policy.py' -v
"$PYTHON" -m training.move_policy.data --corpus "$DATA_ROOT/replays-diverse-3000" --out "$OUTPUT"
"$PYTHON" -m training.move_policy.train --data "$OUTPUT" \
  --out "$DATA_ROOT/runs/observation-policy-pilot-${SLURM_JOB_ID}" \
  --device cpu --smoke --epochs 2 --patience 0 --threads 4
