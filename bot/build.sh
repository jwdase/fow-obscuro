#!/usr/bin/env bash
# Course build step: compiles fow_bot from source. The server runs this with
# g++ 12.2 on 2 cores, with no network, and allows 5 minutes; a build error
# fails validation, so every optional part below is allowed to fail quietly.
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-g++}"
# The course image provides g++ 12.2 with C++20, so the first probe passes there.
# On an older build host, prefer a versioned g++ over failing the submission.
if ! "$CXX" -std=c++20 -x c++ -fsyntax-only /dev/null 2> /dev/null; then
    for alt in g++-14 g++-13 g++-12 g++-11 g++-10; do
        if command -v "$alt" > /dev/null 2>&1 \
           && "$alt" -std=c++20 -x c++ -fsyntax-only /dev/null 2> /dev/null; then
            echo "build: $CXX does not support C++20; using $alt instead" >&2
            CXX="$alt"
            break
        fi
    done
fi
SRC=(src/main.cpp src/chess.cpp src/belief.cpp src/eval.cpp src/solver.cpp src/priors.cpp)
# -Wall -Wextra as in the course C++ starter; the tree is warning-free under them,
# but they are not errors here: a new compiler must not fail the submission.
COMMON=(-std=c++20 -O2 -DNDEBUG -pthread -Wall -Wextra -o fow_bot "${SRC[@]}"
        -static-libstdc++ -static-libgcc)

# x86-64-v2 (SSE4.2 + POPCNT) is the baseline this bot is tuned for. If the build
# host rejects it, fall back to plain x86-64 rather than failing the submission.
if ! "$CXX" -march="${BOT_ARCH:-x86-64-v2}" "${COMMON[@]}"; then
    echo "build: -march=${BOT_ARCH:-x86-64-v2} failed; retrying without it" >&2
    "$CXX" "${COMMON[@]}"
fi
strip fow_bot 2>/dev/null || true   # the writable workspace is RAM and counts to the 4 GiB
./fow_bot --self-check               # refuses to ship a binary that cannot start

# Optional Stockfish leaf evaluator, off by default so that a local build produces
# exactly what the upload produces: the submitted ZIP ships no Stockfish, so `auto`
# resolves to the material evaluator there. Build it with WITH_STOCKFISH=1 to
# reproduce the Stockfish experiments. A failure or timeout leaves no ./stockfish.
if [ "${WITH_STOCKFISH:-0}" = 1 ] && [ -f third_party/stockfish/src/Makefile ]; then
    if timeout "${SF_TIMEOUT:-180}" make -C third_party/stockfish/src -j"${JOBS:-2}" build \
            ARCH="${SF_ARCH:-x86-64-avx2}" COMP=gcc CXX="$CXX" \
            EXTRALDFLAGS="-static-libstdc++ -static-libgcc" > stockfish-build.log 2>&1; then
        cp third_party/stockfish/src/stockfish ./stockfish
    else
        echo "build: stockfish build failed or timed out; using the material evaluator" >&2
    fi
fi
