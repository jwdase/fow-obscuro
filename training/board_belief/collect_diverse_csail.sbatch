#!/usr/bin/env bash
#SBATCH --job-name=fow-diverse-replays
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:50:00
#SBATCH --output=runs/diverse-%j.out
#SBATCH --error=runs/diverse-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
OUTPUT="${BELIEF_CORPUS:-/data/scratch/hcs/fow-obscuro-data/replays-diverse-3000}"
mkdir -p "$OUTPUT"
git rev-parse HEAD > "$OUTPUT/revision.txt"
git diff --binary > "$OUTPUT/source.diff"
tar --exclude=__pycache__ -czf "$OUTPUT/source.tar.gz" training/board_belief tests/test_board_belief_diverse.py
"$PYTHON" -m unittest discover -s tests -p 'test_board_belief_diverse.py' -v
"$PYTHON" -m training.board_belief.diverse_download --out "$OUTPUT" --games 3000 \
  --interval .3 --exclude-replays /data/pulkitag/misc/hcs/fow-obscuro-data/replays/raw
# Scratch is a working copy. This archive is mirrored to durable local storage.
tar -czf "$OUTPUT.tar.gz" -C "$(dirname "$OUTPUT")" "$(basename "$OUTPUT")"
sha256sum "$OUTPUT.tar.gz" > "$OUTPUT.tar.gz.sha256"
