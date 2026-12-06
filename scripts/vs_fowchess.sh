#!/usr/bin/env bash
# Build the hacosi/fowchess bot (Python + its bundled Stockfish 11) and play it.
#   bash scripts/vs_fowchess.sh [GAMES] [PARALLEL] [extra fow_bot args...]
# Both bots get the same 1-second per-move budget; the clock is the course's 180+2.
set -euo pipefail
cd "$(dirname "$0")/.."
GAMES="${1:-20}"; PARALLEL="${2:-3}"; shift $(( $# > 2 ? 2 : $# ))
FOWCHESS="${FOWCHESS:-$HOME/projects/fow-external/fowchess}"
PY="$PWD/.venv/bin/python"
if [ ! -x "$FOWCHESS/bot/stockfish" ]; then
    (cd "$FOWCHESS/bot" && PATH="$(dirname "$PY"):$PATH" \
        CXX="${CXX:-/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/g++}" bash build.sh)
fi
"$PY" arena/arena.py \
    --a "obscuro=bot/run.sh --budget 1.0 $*" \
    --b "fowchess=env PYTHON=$PY bash $FOWCHESS/bot/run.sh --max-time 1.0" \
    --games "$GAMES" --parallel "$PARALLEL" --out "results/vs-fowchess-$(date +%Y%m%d-%H%M%S)"
