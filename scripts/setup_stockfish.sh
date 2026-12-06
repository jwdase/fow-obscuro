#!/usr/bin/env bash
# Fetch Stockfish 19's NNUE net (checksum-verified) and build bot/stockfish + bot/fow_bot.
# The source in bot/third_party/stockfish is the unmodified sf_19 release tarball.
# Run inside the allocation, e.g.  srun --jobid=JOB --overlap -c 8 bash scripts/setup_stockfish.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SF=bot/third_party/stockfish/src
NET=$(grep -oE 'nn-[0-9a-f]{12}\.nnue' "$SF/evaluate.h" | head -1)
if [ ! -f "$SF/$NET" ]; then
    curl -sSfL -o "$SF/$NET.tmp" "https://tests.stockfishchess.org/api/nn/$NET" ||
        curl -sSfL -o "$SF/$NET.tmp" "https://github.com/official-stockfish/networks/raw/master/$NET"
    # A Stockfish net is named after the first 12 hex digits of its SHA-256.
    sum=$(sha256sum "$SF/$NET.tmp" | cut -c1-12)
    if [ "nn-$sum.nnue" != "$NET" ]; then echo "checksum mismatch for $NET" >&2; exit 1; fi
    mv "$SF/$NET.tmp" "$SF/$NET"
fi
export CXX="${CXX:-/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/g++}"
JOBS="${JOBS:-8}" bash bot/build.sh
printf 'uci\nisready\nposition startpos\ngo depth 1\nquit\n' | ./bot/stockfish | grep -E '^id name|bestmove'
