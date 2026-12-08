# Full-history training on 3,000 diverse games

The first larger fit keeps the existing 273,145-parameter BoardRanker and trains
from scratch with seed 17. Inputs contain only each player's observation and
own-move history. The frozen chronological split is 2,400 training games,
300 validation games and 300 final test games.

Dataset: `/data/scratch/hcs/fow-obscuro-data/datasets/diverse60k-v1`.
Fingerprint: `9afcf79ef2cefbabe91d5a0a1c1240ffaf80b392865834a37c4065bf0c244520`.
Preprocessing job 3348388 completed in 1h19m04s. The 142,688,392,512-byte
candidate corpus contains 246,275 decisions. Independent validation checked
all 201,240 positive numeric labels and causal histories. Training uses the
147,008 covered ambiguous decisions in the training partition; missing true
boards remain missing and are reported separately as coverage.

Protocol: full history, batch size 32, at most 256 candidates per training
example, AdamW with learning rate 0.0003 and its default weight decay 0.01,
gradient norm clipped to 1.0. At most 20 epochs, stopping after four complete
epochs without strictly improving full-candidate validation NLL. Epoch zero
is also eligible for selection. Validation scores every candidate in chunks;
test is evaluated only after selecting a checkpoint by validation NLL.

Launch from the scratch checkout with
`sbatch training/board_belief/train_diverse_csail.sbatch`.
This requests one L40S, four CPUs, 16 GiB RAM and four hours. Startup runs the
board-belief tests and CUDA forward/backward checks before touching the corpus.

Default run directory:
`/data/scratch/hcs/fow-obscuro-data/runs/diverse-history-v1`.
The selected model is `full-history-seed-17/best.pt`. A separate `last.pt`
contains optimizer and RNG state to resume at completed epoch boundaries.
Per-epoch metrics, progress logs, source provenance and final per-decision
validation/test scores are retained. Resubmit the same script and directory
to resume; incompatible protocols or source changes are rejected. Completed
runs return their saved results rather than retraining.

This is a single-seed offline fit. It does not yet establish a playing-strength
improvement or modify the live bot. Preserve selected checkpoints and compact
reports outside scratch after completion; raw replays already have a local mirror.

## Completed first fit

Job 3357068 completed successfully in **3h19m00s**. It stopped after five epochs
because validation NLL failed to improve for four epochs. Validation selected
**epoch 1**. Sampled training loss kept decreasing (3.2756 at epoch 1 to 2.3367
at epoch 5), while full-candidate validation NLL worsened (4.3544 to 4.7992).
Further epochs of this protocol were not warranted by validation.

On the 300 frozen test games, conditional ambiguous NLL is **4.6220**, versus
**5.7694** for uniform weighting over the same distinct candidate boards.
Conditional top-1 is **16.80%**, versus **3.89%** uniform; top-5 is **37.81%**.
These ranking metrics use 20,856 covered ambiguous decisions. Candidate coverage
is **82.57%** over all 27,185 test decisions. Unconditional ambiguous top-1 is
13.71%. Candidate coverage remains a separate limitation.

The selected checkpoint and complete run are mirrored locally in Git-ignored
`data/board-belief/diverse-history-v1/`. Both checkpoint checksums matched the
cluster originals. Selected `full-history-seed-17/best.pt` SHA-256:
`95935d1b8d61d1619990de0e5e398c416ca56412077bf053740da6d89085a12a`.

The later usefulness audit and whole-game bootstrap results are summarized in
[`../PRIORS_AUDIT.md`](../PRIORS_AUDIT.md). These are offline prediction results,
with no arena or Elo measurement yet.
