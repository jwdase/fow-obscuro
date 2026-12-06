#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$ROOT/build"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -I "$ROOT/bot/src" \
  "$ROOT/training/board_belief/candidates.cpp" \
  "$ROOT/bot/src/chess.cpp" "$ROOT/bot/src/belief.cpp" \
  -o "$ROOT/build/belief_candidates"
