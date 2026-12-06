#!/usr/bin/env bash
#SBATCH --job-name=fow-belief-shards
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=runs/shards-%j.out
#SBATCH --error=runs/shards-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/pulkitag/misc/hcs/fow-obscuro-data}"
OUTPUT="$DATA_ROOT/datasets/history60k-${SLURM_JOB_ID}"
mkdir -p "$OUTPUT"
git rev-parse HEAD > "$OUTPUT/revision.txt"
git diff --binary > "$OUTPUT/source.diff"
tar --exclude=__pycache__ -czf "$OUTPUT/source.tar.gz" training/board_belief tests/test_board_belief_stream.py
bash training/board_belief/build_candidates.sh
"$PYTHON" -m unittest discover -s tests -p 'test_board_belief*.py' -v
"$PYTHON" -m training.board_belief.stream_data \
  --replays "$DATA_ROOT/replays/raw" --out "$OUTPUT" --cap 60000 \
  --tracker-seed 17 --split-seed 17 --workers 4 \
  --exclude-holdout-config "$DATA_ROOT/audits/coverage-3339898/cap-60000/config.json"
printf '%s\n' "$OUTPUT" > "$DATA_ROOT/last-history-dataset.txt"
