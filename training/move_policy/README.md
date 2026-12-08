# Observation-to-action prior

An independent behavior-cloning pipeline predicts the next UCI move from the
player's **current 64-square FoW observation and player color**. It reuses the
3,000-game replay corpus and frozen chronological 2,400/300/300 game split.
It does not need the C++ solver or board-belief candidate files. Full-history
policy inputs are a later experiment; this baseline has no recurrent state.

## Demonstrators

There are no reliable per-game historical Elo ratings in these replays. The
pipeline therefore fits a regularized Bradley-Terry model to **training results
only**, accounting for opponents and treating each team/version pair separately.
Draws count as half points; an L2 penalty of 2 shrinks sparse records toward zero.
The top quarter of versions with at least five non-self training matches provide
demonstrations. All moves by those versions count, including their losses.
This is a corpus-relative strength proxy, not a claim that these are the actual
best server players. New versions receive no inherited current leaderboard Elo.

Selection is frozen before applying it to validation/test games. The model trains
only on expert-side training moves, selects checkpoints on expert validation NLL,
and reports expert and all-player metrics separately. Versions absent from the
selected training actors remain outside the expert evaluation subset. Metrics
are also reported for ply >= 20 to show performance beyond early openings.

## Data and model

At ply t, inputs come from the mover's observation in frame t. The label is
`frames[t+1].move`. No full boards, opponent observations, future observations,
actor IDs, outcomes, or hidden-board legal-move masks enter the network. Player
identity and expert flags are dataset bookkeeping only. Independent validation
reconstructs every observation/action pair, checks raw and output checksums, and
refits selection from training results. Duplicate sequences cannot cross splits.

The vocabulary has 4,208 fixed UCI actions: all distinct source/destination square
pairs plus geometrically valid promotions, including underpromotions. A small MLP
uses 16-dimensional piece embeddings and two 256-wide hidden layers with ReLU and
dropout 0.1. It outputs unmasked logits over the vocabulary. This vocabulary
contains illegal moves in particular positions; raw move-prediction metrics are
therefore not standalone playing metrics.

For integration, `ObservationPolicy.eval().legal_distribution(obs, side, moves)`
restricts and normalizes scores over the bot's supplied legal actions. Current
observation alone does not fully determine castling/en-passant state, so legality
comes from the bot's available information. The live bot is unchanged here.

Training uses seed 17, AdamW (lr 0.0003, weight decay 0.01), batches of 256,
cross entropy with label smoothing 0.05 and gradient clipping at 1.0. Stop after
four epochs without strictly improving expert validation NLL, at most 20 epochs.
The epoch-zero model is eligible for selection. A +1-smoothed expert training-move
frequency prior provides a baseline without observation input. Test scores are
computed only after selection; a capped smoke run never decodes test examples.
Top-1/top-5 award fractional credit for ties. These scores measure imitation,
not game wins or Elo. Better demonstrations and equal-time arena tests remain
necessary before deployment.

## Cluster runs

Use the existing Python environment from board-belief training; no new packages
are required. Preprocessing and all training run through Slurm:

```bash
sbatch training/move_policy/prepare_csail.sbatch
# The pilot is fast enough on CPU that the full baseline can run alongside
# the GPU board model. The dependency prevents use of failed preparation:
sbatch --dependency=afterok:PILOT_JOB training/move_policy/train_cpu_csail.sbatch
# Optional GPU alternative for larger future experiments:
sbatch --dependency=afterok:PILOT_JOB,afterany:BOARD_JOB training/move_policy/train_csail.sbatch
```

CPU preparation runs the policy tests, builds and validates the dataset, then fits
a two-epoch capped smoke model. The GPU job runs a separate tiny CUDA smoke model
before the full fit. The CPU/GPU smoke runs use separate output directories.

Data: `/data/scratch/hcs/fow-obscuro-data/datasets/observation-policy-v1`.
CPU run: `/data/scratch/hcs/fow-obscuro-data/runs/observation-policy-cpu-v1`.
Optional GPU run: `/data/scratch/hcs/fow-obscuro-data/runs/observation-policy-v1`.
`best.pt` contains selected weights, model config and action vocabulary. `last.pt`
contains optimizer/RNG state, metric history and selected weights, allowing safe
resumption after a completed epoch even if interrupted between file writes.
Source and dataset hashes reject incompatible resumes. Reusing a completed run
returns saved metrics. Raw replays already have a local mirror; mirror selected
checkpoints and compact policy reports off scratch after completion.

## Initial preparation

CPU job 3357625 passed all six tests, independently validated 246,275 examples,
and completed a two-epoch, 2,000-training-example smoke fit. The test split was
not scored in that smoke fit. Its reduced validation NLL demonstrates functioning
optimization; the frequency prior still has lower NLL, so the pilot does not
establish a useful learned policy.

The frozen selection contains 72 versions. Expert training includes 55,456 moves
from 1,040 games; expert validation has 1,904 moves from 36 games; expert test has
4,000 moves from 69 games. All-player validation/test retain 300 games each.
Expert selection is sparse in the later temporal partitions, so metrics on that
subset need to be read alongside the all-player results.

Policy dataset fingerprint:
`444f9c6f8a6190a05b99f2dcd191951ae73423a9e213a9db040c34f45af658ea`.

## First full fit

Job **3357683 completed successfully in 2m25s**, with four CPUs and about 531 MiB
peak RSS. It trained all 20 epochs; expert validation NLL selected **epoch 19**.
The network has 1,414,000 parameters. No GPU policy job was queued: the measured
CPU fit was fast enough to run alongside board-model job 3357068.

The selected checkpoint was evaluated once on the frozen test split:

| Test subset | Model NLL | Frequency NLL | Model top-1 | Frequency top-1 | Model top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All players, 300 games / 27,185 moves | 4.4444 | 6.7897 | 13.64% | 1.00% | 35.97% |
| Selected versions, 69 games / 4,000 moves | 4.4238 | 6.8277 | 13.83% | 1.13% | 36.13% |

For ply >= 20, top-1 is 8.34% on all-player moves and 7.83% on selected-version
moves. These are predictions of the demonstrated action over the full unmasked
vocabulary. The frequency baseline has no observation input; it is not a uniform
prior over legal moves and does not establish an advantage over the existing
solver. This is one seed and one training protocol, not a playing-strength test.

Local Git-ignored copies preserve the complete dataset at
`data/move-policy/observation-policy-v1/` and the full run at
`data/move-policy/observation-policy-cpu-v1/`. Both checkpoint checksums matched
the cluster originals after copying. The selected model is `best.pt` in the run
directory; its SHA-256 is
`9557a0634f5389fe4dbee0b9bd2778530217da7b467ab1f214a2e33233e9e2b7`.

## Stronger baseline audit

Audit job 3359785 compared both distributions on the same observation-only
plausible move sets. Selected-version test top-1 improves from 4.21% uniform to
14.80%, but NLL **worsens from 3.3158 to 3.8592**. All recorded test moves were
in the generated sets; castling/en-passant possibilities are deliberate
supersets because this input has no history. This supports learned ranking
preferences, while cautioning against raw probabilities as a search prior.
See [`../PRIORS_AUDIT.md`](../PRIORS_AUDIT.md) for later-position results,
paired whole-game bootstrap bounds, limitations and the board-model comparison.
