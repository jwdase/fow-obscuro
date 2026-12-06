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
