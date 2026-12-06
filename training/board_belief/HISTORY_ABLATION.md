# History versus current observation at 60,000 positions

**Full history provided a small, consistent advantage on this held-out sample.**
Both learned priors outperformed uniform candidate weighting. This supports
keeping explicit history for the next prototype, but does not establish an Elo gain.

## Held-out results

The table averages three paired training seeds on the same 40 test games.
Ranking metrics use 2,907 ambiguous decisions where the true board is present;
single-candidate and missing-target cases do not inflate these scores.

| Prior | Conditional NLL, lower is better | Conditional top-1 | Conditional top-5 | Unconditional ambiguous top-1 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 5.5230 | 4.76% | — | — |
| Current observation | 4.7816 | 16.90% | 38.65% | 13.69% |
| Full history | **4.7237** | **17.56%** | 38.62% | **14.22%** |

Full-history minus current-only NLL was **−0.0579**, with a paired whole-game
bootstrap 95% interval of **[−0.1102, −0.0063]**. All three seeds favored history
on NLL and top-1; top-5 was essentially tied. The history top-1 advantage was
about **0.65 percentage points**, much smaller than either model's improvement
over uniform. This interval is conditional on the three trained seeds and these
40 test game groups; it is not a guarantee about new opponents or training corpora.

All six fits selected **epoch 1** using validation NLL. Subsequent epochs reduced
training loss while worsening validation NLL, so overfitting remains substantial.
The 200-game corpus is a useful controlled pilot, not a final large-scale model.
Its test coverage is only **81.89%** for both modes; neither ranker can recover
an absent candidate. The corpus is a fixed recent-game sample, with no independent
future-time or unseen-opponent holdout.

## Frozen experiment

- 200 public server games, including full games through the last actual decision.
- Tracker cap 60,000, tracker seed 17, identical candidates for both models.
- Split: 120 training / 40 validation / 40 test games. The 24 already inspected
  audit games are forced into training. Complete move-sequence duplicates are
  grouped; this sample contains 200 distinct sequences.
- 17,295 decisions: 10,302 training / 3,211 validation / 3,782 test.
- Covered ambiguous training decisions: 8,033. Missing targets remain missing.
- Test coverage: 3,097 / 3,782 (81.89%); ranking metrics use the 2,907 covered
  ambiguous decisions. Validation coverage is 75.65%.
- Candidate data: 9,488,213,760 bytes of per-game uint8 arrays, loaded with a
  bounded memory-map cache. No full candidate tensor corpus is loaded into RAM.

Independent validation checked all 14,217 positive labels against replay boards
after numeric serialization, and all 1,709 overlapping seed-17 audit decisions
matched in candidate count and true-board membership. All 18 unit tests passed.
CUDA forward/backward and full-candidate scoring checks passed for both modes.

## Compared models

Both use the same 273,145-parameter network and board scorer. Full-history sees
the player's observation/own-move prefix. Current-observation sees one observation
and player color, with own-move features zeroed. Both share history-filtered
tracker candidates, so this tests explicit network input history, not all uses
of history in the bot.

Training seeds: 17, 31, 47, paired across modes with identical initialization,
row orders, sampled negatives, and optimizer budgets. Each fit runs 10 epochs,
AdamW at 0.001, batches of 8, up to 256 training candidates. Validation/test
score every candidate in chunks. Validation NLL selects the checkpoint, including
the untrained epoch-0 model; test follows selection. Mode order is counterbalanced.

The primary comparison is full-history minus current-only conditional ambiguous
NLL (negative favors history). A paired bootstrap resamples complete game groups
while retaining all turns and the paired training seeds. This does not estimate
uncertainty over entirely new training corpora or all possible training seeds.

## Provenance

Frozen dataset:
`/data/pulkitag/misc/hcs/fow-obscuro-data/datasets/history60k-3340089/`

Dataset fingerprint:
`aee5cdb2e430df1bd3bb4ec078c68a601c848e63d03a723746da0686cdcd9a33`

Preprocessing job `3340089` completed in 6m42s with 4 CPUs; independent validation
job `3340110` passed. CUDA check `3340091` passed. Two initial longer GPU
allocations were cancelled by Slurm before code/log creation. The actual
comparison uses wrapped launch `3340223`, one L40S GPU, 4 CPUs, 8 GiB host memory,
and a 20-minute allocation with atomic resumable checkpoints. It completed all
six fits successfully in **19m07s**, with about **5.3 GiB** peak host RSS. The
queued contingency `3340300` immediately exited because the report already existed;
no extra model training or checkpoint resumption was needed.

Run directory:
`/data/pulkitag/misc/hcs/fow-obscuro-data/runs/history-ablation-3340223/`

The run records source snapshots, protocol/source hashes, RNG/optimizer state,
per-epoch validation curves, selected checkpoints, and final per-decision metrics.
Local Git-ignored cache: `data/board-belief/history-ablation-3340223/`.
The complete per-seed table is in `REPORT.md`; raw aggregates and bootstrap bounds
are in `comparison.json`. Each model directory has `best.pt`, `last.pt`, and
per-decision validation/test records. All six run protocols were checked against
the same implementation hash and frozen dataset fingerprint after completion.
The lowest-validation-NLL history checkpoint is
`full-history-seed-31/best.pt` (validation NLL 4.7456), selected independently of
its test result.

These experiments do not change the playing bot. A next prototype should export
the history model selected by validation, use its probabilities conservatively,
and compare weighted versus uniform search at equal total thinking time. More
independent games and regularization are needed to address the early overfitting.
