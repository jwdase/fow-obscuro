#!/usr/bin/env bash
# Entry point used by the course server and by arena/arena.py.
cd "$(dirname "$0")"
exec ./fow_bot "$@"
