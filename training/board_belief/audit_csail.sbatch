#!/usr/bin/env bash
# Build/test build/belief_candidates before submitting this array.
#SBATCH --job-name=fow-coverage
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-2%3
#SBATCH --output=runs/coverage-%A_%a.out
#SBATCH --error=runs/coverage-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export PYTHONUNBUFFERED=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/pulkitag/misc/hcs/fow-obscuro-data}"
AUDIT_ROOT="$DATA_ROOT/audits/coverage-${SLURM_ARRAY_JOB_ID}"
CAPS=(2048 8192 60000)
CAP="${CAPS[SLURM_ARRAY_TASK_ID]}"
mkdir -p "$AUDIT_ROOT/cap-$CAP"
git rev-parse HEAD > "$AUDIT_ROOT/cap-$CAP/revision.txt"
git diff --binary > "$AUDIT_ROOT/cap-$CAP/source.diff"
tar --exclude=__pycache__ -czf "$AUDIT_ROOT/cap-$CAP/source.tar.gz" \
  AGENTS.md training/board_belief tests/test_board_belief.py tests/test_board_belief_audit.py \
  bot/src/chess.h bot/src/chess.cpp bot/src/belief.h bot/src/belief.cpp
"$PYTHON" -m training.board_belief.audit run \
  --replays "$DATA_ROOT/replays/raw" --out "$AUDIT_ROOT/cap-$CAP" \
  --cap "$CAP" --seeds 17 31 --workers "${SLURM_CPUS_PER_TASK:-2}" \
  --sample-every 10 --timeout 600
