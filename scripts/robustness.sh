#!/usr/bin/env bash
# Robustness sweep with the material evaluator: the course baseline, uniform
# random and self-play, under the sandbox the arena emulates.
#   bash scripts/robustness.sh [BASE] [INCREMENT] [PARALLEL] [TAG]
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-180}"; INC="${2:-2}"; PARALLEL="${3:-3}"; TAG="${4:-${BASE}p${INC}}"
PY=.venv/bin/python
common=(--base-time "$BASE" --increment "$INC" --memory-gb 4 --parallel "$PARALLEL")
$PY arena/arena.py --a 'obscuro=bot/run.sh' \
    --b "baseline=$PY referee/baseline.py" --games 12 "${common[@]}" \
    --out "results/robust-baseline-$TAG"
$PY arena/arena.py --a 'obscuro=bot/run.sh' \
    --b "uniform=$PY referee/uniform_random.py" --games 6 "${common[@]}" \
    --out "results/robust-uniform-$TAG"
$PY arena/arena.py --a 'obscuro-a=bot/run.sh' \
    --b 'obscuro-b=bot/run.sh' --games 6 "${common[@]}" \
    --out "results/robust-selfplay-$TAG"
$PY scripts/profile_report.py results/robust-*-"$TAG"
