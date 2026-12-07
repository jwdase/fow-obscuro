#!/usr/bin/env bash
#SBATCH --job-name=fow-diverse-60k
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --account=csail
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=runs/diverse-60k-%j.out
#SBATCH --error=runs/diverse-60k-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${BELIEF_PYTHON:-/data/pulkitag/misc/hcs/venvs/grpo/bin/python}"
DATA_ROOT="${BELIEF_DATA_ROOT:-/data/scratch/hcs/fow-obscuro-data}"
CORPUS="$DATA_ROOT/replays-diverse-3000"
# Reusing this directory resumes completed game shards, with strict provenance checks.
OUTPUT="${BELIEF_DATASET:-$DATA_ROOT/datasets/diverse60k-v1}"
PROVENANCE="$OUTPUT/provenance/${SLURM_JOB_ID:?}"
mkdir -p "$PROVENANCE"
git rev-parse HEAD > "$PROVENANCE/revision.txt"
git diff --binary > "$PROVENANCE/source.diff"
tar --exclude=__pycache__ -czf "$PROVENANCE/source.tar.gz" training/board_belief tests/test_board_belief*.py
cp "$CORPUS/integrity.json" "$CORPUS/splits.json" "$PROVENANCE/"
sha256sum "$CORPUS/manifest.json" > "$PROVENANCE/manifest.sha256"
bash training/board_belief/build_candidates.sh
"$PYTHON" -m unittest discover -s tests -p 'test_board_belief*.py' -v
"$PYTHON" -m training.board_belief.stream_data \
  --replays "$CORPUS/raw" --out "$OUTPUT" --cap 60000 \
  --tracker-seed 17 --split-seed 17 --workers 4 \
  --splits "$CORPUS/splits.json" --min-free-gb 64
"$PYTHON" -m training.board_belief.validate_stream --data "$OUTPUT" --replays "$CORPUS/raw"
printf '%s\n' "$OUTPUT" > "$DATA_ROOT/last-diverse-dataset.txt"
