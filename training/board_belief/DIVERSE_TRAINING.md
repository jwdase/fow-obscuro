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
