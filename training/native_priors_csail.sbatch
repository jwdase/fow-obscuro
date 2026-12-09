#!/usr/bin/env bash
#SBATCH --job-name=fow-native-priors
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=runs/native-priors-%j.out
#SBATCH --error=runs/native-priors-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/scratch/hcs/fow-obscuro-data}"
OUTPUT="$DATA_ROOT/exports/native-priors-v1"
CHECK="$DATA_ROOT/runs/native-integration-${SLURM_JOB_ID:?}"
BOARD="$DATA_ROOT/runs/diverse-history-v1/full-history-seed-17/best.pt"
ACTION="$DATA_ROOT/runs/observation-policy-cpu-v1/best.pt"
mkdir -p "$OUTPUT" "$CHECK"
git rev-parse HEAD > "$CHECK/revision.txt"
git diff --binary > "$CHECK/source.diff"
tar --exclude=__pycache__ -czf "$CHECK/source.tar.gz" bot/src bot/build.sh bot/run.sh training tests scripts/package.py
"$PYTHON" -m training.export_priors --board "$BOARD" --action "$ACTION" --out "$OUTPUT"
g++ -std=c++20 -O2 -pthread -Wall -Wextra -I bot/src -o build/prior_probe \
  tests/prior_probe.cpp bot/src/chess.cpp bot/src/priors.cpp
"$PYTHON" -m training.verify_native_priors --board "$BOARD" --action "$ACTION" \
  --models "$OUTPUT" --replays "$DATA_ROOT/replays-diverse-3000/raw"
bash bot/build.sh
g++ -std=c++20 -O2 -pthread -Wall -Wextra -o build/fow_selftest-priors \
  bot/src/selftest.cpp bot/src/chess.cpp bot/src/belief.cpp bot/src/eval.cpp bot/src/solver.cpp bot/src/priors.cpp
build/fow_selftest-priors cfr
build/fow_selftest-priors belief 4 17 100
# Keep this small test environment off scratch and separate from training packages.
TEST_ENV="${FOW_TEST_ENV:-/data/pulkitag/misc/hcs/venvs/fow-tests}"
if [ ! -x "$TEST_ENV/bin/python" ]; then "$PYTHON" -m venv "$TEST_ENV"; fi
"$TEST_ENV/bin/python" -m pip install --disable-pip-version-check 'chess==1.11.2'
"$TEST_ENV/bin/python" tests/gen_vectors.py --games 20 --max-plies 160 --seed 2026 --out "$CHECK/vectors.txt"
build/fow_selftest-priors vectors "$CHECK/vectors.txt"
"$TEST_ENV/bin/python" -m training.verify_bot_priors --models "$OUTPUT" --out "$CHECK"
printf '%s\n' "$CHECK" > "$DATA_ROOT/last-native-integration.txt"
