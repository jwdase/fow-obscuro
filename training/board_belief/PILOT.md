# First board-belief smoke run

Completed on 2026-12-06 as Slurm job **3339437** on `groenig-6` / `tig-cpu`.
Elapsed: **2m13s**, **2 CPU cores**, peak RSS approximately **1.09 GiB**;
the job exited successfully. All **9 tests passed**, including the PyTorch tests.

## Data and model

- 16 public server replays, collected with a single rate-limited downloader.
- Up to the first 40 plies; both player perspectives, each on its own turn.
- Tracker cap: 2,048 positions. No true boards injected into candidate sets.
- Whole-game split: 10 training / 3 validation / 3 test games, seed 17.
- Decision examples: 397 training / 100 validation / 120 test.
- 235 training decisions had multiple candidates with the true board present.
- 273,145-parameter GRU history encoder plus shared candidate-board scorer.
- Five epochs, AdamW at 0.001, batches of 8, up to 128 sampled training candidates.
- Complete candidate sets used for validation and test, including missing-target
  accounting. Checkpoint selected by validation NLL: **epoch 1**.

## Held-out test

| Metric | Learned model | Uniform over candidates |
| --- | ---: | ---: |
| Conditional ambiguous top-1 | **23.86%** | 3.84% |
| Conditional ambiguous NLL (lower is better) | **3.118** | 4.660 |
| Conditional ambiguous top-5 | 54.55% | — |
| Unconditional ambiguous top-1 | 18.75% | — |

There were 120 test decisions; the tracker contained the true board on **95/120
(79.17%)**. Of 112 ambiguous decisions, 88 contained the true board, and the
model ranked it first on 21. Conditional metrics use those 88 decisions;
unconditional ambiguous top-1 uses all 112 and counts missing targets as failures.
Single-candidate decisions do not inflate the ranking result.

This establishes that the pipeline runs and the learned ranking has a signal
on this tiny sample. It does **not** establish an Elo gain, calibration on other
opponents, or improved search. Validation NLL worsened after epoch 1 while
training loss fell: overfitting is already visible. Only three games were held
out, their turns are correlated, and only opening/early-middle-game positions
were included. The small tracker cap also loses the true board frequently.

Before scaling, compare coverage at larger caps and later plies, add a
current-observation-only ablation, and evaluate on more games with opponent/time
holdouts. Keep the existing test sample frozen for this run.

## Artifacts

Cluster run directory:
`/data/pulkitag/misc/hcs/fow-obscuro-data/runs/pilot-3339437/`

- `model/best.pt`, `model/last.pt`: model and optimizer/RNG checkpoints.
- `model/evaluation.json`, `model/metrics.jsonl`, `model/run.json`: metrics and configuration.
- `dataset/`: split files, compressed examples, counts, raw-file and bridge hashes.
- `source.tar.gz`, `source.diff`, `revision.txt`, `environment.json`: provenance.

The run used the uncommitted pilot source based on main at `77bf5b7`; its source
snapshot records exactly what ran. A local, Git-ignored cache is at
`data/board-belief/pilot-3339437/`. Replays remain in the cluster's
`fow-obscuro-data/replays/` directory. Source code lives on `hs/board-belief-prior`;
the playing bot has not been changed.
