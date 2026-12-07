# Board-belief pilot

Learn `P(board placement | player's observations and own moves so far)` over a
variable set of candidates supplied by the existing C++ belief tracker. This is
a small offline feasibility test, not an Elo claim or a change to the live bot.

The first completed smoke run and its limitations are recorded in [PILOT.md](PILOT.md).

The bridge receives neither true boards nor opponent moves. It updates the real
tracker after every observation, then exports its candidates at the player's
decision points. The current frame precedes the next move. The final, terminal
frame is excluded. A replay's true board is matched against candidates only
afterward; missing truth is recorded with target `-1`, never injected. States
that differ only in castling/en-passant rights are merged into one placement.
The tracker remains approximate after capping or recovery, just as in the bot.

The model embeds each observation and own move, encodes the complete prefix
with a GRU, and scores each candidate board with a shared encoder. Its candidate
scores are permutation equivariant. All model inputs are explicit; labels,
results, other-player observations, and future frames are not input features.

## Local preprocessing

From the repository root, using Python 3.10+ and a C++20 compiler:

```sh
bash training/board_belief/build_candidates.sh
python3 -m unittest discover -s tests -p 'test_board_belief*.py' -v
python3 -m training.board_belief.download --out data/replays --games 16
python3 -m training.board_belief.prepare --replays data/replays/raw \
  --out data/pilot-v1 --cap 2048 --max-plies 40
```

Downloads use one worker, request pacing, retries, atomic compressed files, and
checksums. The manifest freezes the selection order and pagination cursor for
resumption. To expand that selection, increase `--games` against the same replay
directory. A preparation directory is a frozen dataset; use a new one to change
the replay set or settings. The pilot reads the selected replays into memory;
use sharded/streamed loading before scaling to the entire archive.

## Training

Install `requirements.txt` into an isolated training environment, or use an
existing compatible interpreter without changing its packages:

```sh
python -m training.board_belief.train --data data/pilot-v1 \
  --out runs/belief-v1 --epochs 5 --device cpu
```

Training samples up to 127 negatives plus the target per example (a sampled
ranking objective). Validation and test always score the FULL candidate set;
their NLL is therefore not directly comparable to sampled training loss.
Whole games, including both colors, stay together in a seeded 60/20/20 split.
Only validation chooses the best checkpoint; test is evaluated once afterward.

Reported metrics include tracker coverage, conditional ambiguous-board NLL,
top-1/top-5/MRR, a uniform prior baseline, and unconditional ambiguous top-1
(missed targets count as failures). Single-candidate examples do not inflate
ranking accuracy. Ties receive fractional credit. A final training-fit metric
checks that the network can learn its training sample. Outputs include source
revision, settings, dataset provenance, metrics, and optimizer/RNG checkpoints.
Checkpoint files are trusted local artifacts; do not load untrusted pickle files.

## CSAIL

Checkout: `/data/pulkitag/misc/hcs/fow-obscuro`, branch `hs/board-belief-prior`.
Persistent raw data and runs: `/data/pulkitag/misc/hcs/fow-obscuro-data`.
The default smoke interpreter is the existing `venvs/grpo/bin/python` (PyTorch
2.9.0); the pilot reads it without installing or changing packages. Override
`BELIEF_PYTHON` to use a dedicated environment later.

```sh
mkdir -p runs
/data/pulkitag/misc/hcs/venvs/grpo/bin/python -m training.board_belief.download \
  --out /data/pulkitag/misc/hcs/fow-obscuro-data/replays --games 16
sbatch training/board_belief/pilot_csail.sbatch
```

The Slurm job reserves 2 CPU cores and 8 GiB for at most 20 minutes on `tig-cpu`.
It builds the bridge, runs tests, prepares both player histories, trains, and
evaluates. There is no GPU reservation, full-archive download, or live-bot change.
`last-pilot.txt` points to the most recently completed successful pilot.

Before larger runs: establish tracker coverage versus cap and game depth; test
history against a current-observation-only baseline; repeat on larger game/time
holdouts; add checkpoint resumption and sharded data processing. Python-to-C++
inference export and search integration come after the offline signal is useful.

## Full-game coverage audit

Completed 24-game, two-seed results are in [COVERAGE_AUDIT.md](COVERAGE_AUDIT.md).

`audit.py` replays both perspectives through the unchanged production tracker,
with two seeds at caps 2,048, 8,192 and 60,000. It includes all decision plies
through the end of each game, excluding the final terminal frame. An optional
C++ audit observer compares labels only after each normal update. Labels never
enter tracker updates or candidate sampling; a test changes all labels and
checks that candidate sets remain identical.

```sh
bash training/board_belief/build_candidates.sh
python3 -m unittest discover -s tests -p 'test_board_belief_audit.py' -v
python3 -m training.board_belief.audit run --replays data/replays/raw \
  --out data/coverage-v1/cap-2048 --cap 2048 --seeds 17 31 --workers 2
# Repeat for cap-8192 and cap-60000, then:
python3 -m training.board_belief.audit compare --root data/coverage-v1
```

The CSAIL array script is `audit_csail.sbatch` (three two-core tasks, 8 GiB each,
45-minute limit). Build/test the bridge in a preceding Slurm job and submit the
array with an `afterok` dependency to avoid concurrent compilation of one binary.
Download the bounded replay sample separately before starting the array.

Traces can resume if settings, binary hash, and input hashes match. Stored output
contains membership, counts, timing, cap/recovery events, and compression sample
sizes. Candidate arrays are discarded immediately after counting or measuring
compression. Reported full-corpus gzip sizes are estimates from every tenth own
decision, exclude histories/metadata, and must not be read as actual disk use.
Runtime separates normal tracker updates from the read-only observer's work.

## Streamed history ablation

The completed 200-game, three-seed comparison is recorded in
[HISTORY_ABLATION.md](HISTORY_ABLATION.md).

`stream_data.py` writes one uint8 board file and a small history/index file per
game. Candidate buffers are memory-mapped with a bounded game cache. Training
decodes only sampled negatives; evaluation scores the entire candidate set in
chunks. Missing targets remain missing. Original JSONL smoke tooling remains
available for reproducing its recorded results.

```sh
python -m training.board_belief.stream_data --replays data/replays/raw \
  --out data/history60k --cap 60000 --workers 4 \
  --exclude-holdout-config data/board-belief/coverage-3339898/cap-60000/config.json
python -m training.board_belief.ablation --data data/history60k \
  --out runs/history-ablation --device cuda --seeds 17 31 47 --epochs 10
```

The compared inputs are (1) the player's entire causal observation/own-move
prefix, and (2) only the current observation and player color. Both use the same
273,145-parameter architecture, tracker candidates, training rows, initial weights
for each paired seed, negative samples, optimizer settings, and epoch budget.
Wall time is measured separately: longer history costs additional computation.
The current-only model still receives the tracker candidate set, which already
encodes history constraints; this is an encoder-input ablation, not a removal of
history from the complete bot.

The 24 games inspected in the audit are forced into training. Exact duplicates
of complete move sequences stay in one split, including duplicates of inspected
games. Remaining games supply validation and test holdouts. Checkpoints are
selected by validation NLL, including the untrained initialization as epoch 0.
Each selected checkpoint is evaluated on test only after training. A paired
game-group bootstrap keeps all turns, training seeds, and duplicate games
together; its interval describes this fixed-seed, sampled-game experiment.

`prepare_stream_csail.sbatch` runs tests and CPU preprocessing.
`check_gpu.py` verifies CUDA forward/backward with both input modes before the
full comparison. Submit `ablation_csail.sbatch` with an `afterok` dependency and
`BELIEF_DATASET` set to the frozen dataset directory. It requests one L40S GPU,
four CPU cores, 8 GiB host memory, and a 20-minute limit. All checkpoints include
optimizer/RNG state; rerunning the same command resumes from completed epochs.
Protocol/source mismatches are rejected. Completed model runs are reused.

CUDA determinism uses PyTorch's deterministic-algorithm settings and the cuBLAS
workspace configuration described in the [PyTorch 2.9 reproducibility notes](https://docs.pytorch.org/docs/2.9/notes/randomness.html).
Matching seeds does not guarantee identical results across different platforms
or PyTorch releases; recorded run metadata identifies the actual environment.

## Diverse replay expansion

The completed, verified 3,000-game corpus is recorded in
[DIVERSE_CORPUS.md](DIVERSE_CORPUS.md).

A server version identifies one team's uploaded revision (`whiteVersion` or
`blackVersion` in each replay). For example, Team A v3 and Team A v12 are two
uploads from the same team. Team B v3 is unrelated. Uploads may change code,
weights or settings, or even repeat the same behavior; a larger version number
does not imply a stronger bot. Current team ratings cannot label old versions'
strength retroactively.

`diverse_download.py` builds a bounded catalog from per-team archive endpoints:
oldest/newest games and sampled version numbers spanning each team's upload
counter. Historical names are considered and actual actor/version identities
are checked after filtering. Selection cycles through primary teams, versions,
weeks and length strata. This deliberately balanced catalog is not a uniform
sample or census of every server game or upload.

```sh
python3 -m training.board_belief.diverse_download --games 3000 \
  --out data/replays-diverse-3000 --exclude-replays data/replays/raw --interval .3
python3 -m training.board_belief.validate_corpus --root data/replays-diverse-3000
python -m training.board_belief.stream_data \
  --replays data/replays-diverse-3000/raw --splits data/replays-diverse-3000/splits.json \
  --out data/diverse-candidates --cap 60000 --workers 4
```

The collector excludes previously inspected IDs and complete move sequences,
deduplicates new complete sequences, validates replay structure/observations,
and writes checksums plus resumable receipts. Chronological split: oldest 80%
train, next 10% validation, newest 10% test (by game creation time). Use the
frozen `--splits` argument during candidate generation. Downloading this corpus
does not run candidate expansion or neural training.

The original project volume filled during expansion. The working checkout is
`/data/scratch/hcs/fow-obscuro`; the raw corpus is under
`/data/scratch/hcs/fow-obscuro-data/replays-diverse-3000`. Source is preserved in
GitHub and compressed raw data/manifests are mirrored into local `data/`.
Scratch is a cache, not the durable copy: [CSAIL scratch has no backups](https://tig.csail.mit.edu/data-storage/nfs/).
`collect_diverse_csail.sbatch` uses one CPU, 4 GiB, a 50-minute limit, one download
worker and request pacing; it creates an archive for the durable local mirror.
