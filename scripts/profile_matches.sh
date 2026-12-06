#!/usr/bin/env bash
# Reprofile fow-obscuro against hacosi/fowchess under the course sandbox:
# two physical cores shared by both bots of a game, 4 GiB each, each bot frozen
# on its opponent's turn, games run by the unmodified course referee.
#
#   A  both bots at their own defaults, 180+3   (what the server would see)
#   B  equal search budgets, ~8 s a move, 180+3 (search quality, time use equal)
#   C  both bots at their own defaults, 180+2   (the Submit page's time control)
#
# usage: bash scripts/profile_matches.sh [GAMES] [PARALLEL] [RUNS=ABC]
set -euo pipefail
cd "$(dirname "$0")/.."
GAMES="${1:-20}"; PARALLEL="${2:-6}"; RUNS="${3:-ABC}"
FOWCHESS="${FOWCHESS:-$HOME/projects/fow-external/fowchess}"
PY="$PWD/.venv/bin/python"
if [ ! -x "$FOWCHESS/bot/stockfish" ]; then
    (cd "$FOWCHESS/bot" && PATH="$(dirname "$PY"):$PATH" \
        CXX="${CXX:-/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/g++}" bash build.sh)
fi
them() { echo "fowchess=env PYTHON=$PY bash $FOWCHESS/bot/run.sh $*"; }

run() {  # run <tag> <base> <inc> <ours-args> <theirs-args>
    local tag=$1 base=$2 inc=$3 ours=$4 theirs=$5
    echo "=== run $tag: ${base}+${inc}  ours[${ours:-defaults}]  theirs[${theirs:-defaults}] ==="
    "$PY" arena/arena.py \
        --a "obscuro=bot/run.sh $ours" --b "$(them $theirs)" \
        --games "$GAMES" --parallel "$PARALLEL" \
        --base-time "$base" --increment "$inc" --memory-gb 4 \
        --out "results/profile-$tag"
}

case "$RUNS" in *A*) run A-defaults-180p3 180 3 "" "" ;; esac
case "$RUNS" in *B*) run B-equal8s-180p3  180 3 "" "--max-time 8.0" ;; esac
case "$RUNS" in *C*) run C-defaults-180p2 180 2 "" "" ;; esac

for d in results/profile-*; do [ -d "$d" ] && "$PY" arena/arena.py --summarize --out "$d"; done
"$PY" scripts/profile_report.py results/profile-*
