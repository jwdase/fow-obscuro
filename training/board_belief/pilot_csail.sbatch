#!/usr/bin/env bash
# Submit from the repository root. Downloads are done separately at a low rate.
# Override the interpreter with --export=ALL,BELIEF_PYTHON=/path/to/python.
#SBATCH --job-name=fow-belief-pilot
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=runs/slurm-%j.out
#SBATCH --error=runs/slurm-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/pulkitag/misc/hcs/fow-obscuro-data}"
RUN_ROOT="$DATA_ROOT/runs/pilot-${SLURM_JOB_ID}"
mkdir -p "$RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/revision.txt"
git diff --binary > "$RUN_ROOT/source.diff"
git status --short > "$RUN_ROOT/git-status.txt"
tar --exclude=__pycache__ -czf "$RUN_ROOT/source.tar.gz" \
  AGENTS.md .gitignore training tests/test_board_belief.py tests/test_board_belief_model.py \
  bot/src/chess.h bot/src/chess.cpp bot/src/belief.h bot/src/belief.cpp
"$PYTHON" -c 'import json, importlib.metadata as m; print(json.dumps({d.metadata["Name"]: d.version for d in m.distributions()}, indent=2, sort_keys=True))' \
  > "$RUN_ROOT/environment.json"
bash training/board_belief/build_candidates.sh
BELIEF_CANDIDATES="$PWD/build/belief_candidates" "$PYTHON" -m unittest discover -s tests -p 'test_board_belief*.py' -v
"$PYTHON" -m training.board_belief.prepare \
  --replays "$DATA_ROOT/replays/raw" --out "$RUN_ROOT/dataset" \
  --cap "${BELIEF_CAP:-2048}" --max-plies "${BELIEF_MAX_PLIES:-40}"
"$PYTHON" -m training.board_belief.train \
  --data "$RUN_ROOT/dataset" --out "$RUN_ROOT/model" \
  --epochs "${BELIEF_EPOCHS:-5}" --threads "$OMP_NUM_THREADS" --device cpu
printf '%s\n' "$RUN_ROOT" > "$DATA_ROOT/last-pilot.txt"
