# Preliminary usefulness of the learned priors

Both models learned transferable signal. **The board-belief prior has the
clearer evidence for improving probability weighting. The action model improves
move ranking, but its raw probabilities perform worse than a stronger uniform
baseline.** Neither model has been integrated into the live bot or tested for
playing strength.

## Board-belief prior

The full-history model finished successfully, early-stopping after five epochs.
Epoch 1 was selected by validation NLL. Its 300-game chronological test split
contains 27,185 decisions, including 20,856 ambiguous decisions with the true
board among the tracker's candidates.

| Covered ambiguous test positions | Model top-1 | Uniform top-1 | Model NLL | Uniform NLL |
| --- | ---: | ---: | ---: | ---: |
| All | 16.80% | 3.89% | 4.6220 | 5.7694 |
| Ply >= 20 | 11.57% | 3.94% | 5.1581 | 5.9503 |
| Ply >= 40 | 7.78% | 3.52% | 5.5961 | 6.0775 |

Lower NLL is better. Uniform means equal weight over exactly the same distinct
candidate boards, not a new candidate generator or a complete bot policy.
Overall model-minus-uniform NLL is **-1.1475**; paired whole-test-game bootstrap
95% interval **[-1.2443, -1.0487]**. The corresponding geometric mean ratio of
true-board probability is **3.15x** uniform. Mean NLL improves within **285/300
games**, and true-board probability improves in 72.7% of scored positions.
The gain persists at ply >= 40: NLL delta **-0.4814**, interval
**[-0.5698, -0.3975]**. This supports useful information beyond opening positions.

Candidate coverage is **82.57%** overall. Missing true boards remain missing;
conditional ranking gains cannot recover them. At ply >= 40 coverage is 79.38%.
In 1.40% of scored test positions the model gives the true board over ten times
less probability than uniform, supporting conservative initial weighting rather
than discarding candidates according to the model alone.

Training loss decreased while validation NLL worsened after epoch 1. This is
evidence that extra epochs of the same setup do not solve generalization.
The sampled-candidate training loss is not directly comparable to full-candidate
validation NLL, but their opposing trends within each metric are informative.

Run: `data/board-belief/diverse-history-v1/full-history-seed-17/`.
The local `preliminary_audit.json` contains subset metrics and bootstrap bounds;
the original `test.jsonl` contains each scored decision. Both checkpoints and all
compact reports are mirrored off scratch.

## Observation-to-action prior

The selected epoch-19 policy has raw-vocabulary top-1 accuracy of 41.77% on
training, 15.13% on validation and 13.83% on test moves from selected versions.
This is a substantial generalization gap. The earlier frequency baseline is
weak because it ignores both the observation and movement geometry.

The stronger audit builds plausible actions **only from current observation and
player color**, then normalizes both the network and uniform baseline over the
same action set. Hidden squares block movement; promotion options are explicit.
Castling rights and exact en-passant history are unknown to this input, so those
moves are deliberately included when geometrically plausible. This is not an
oracle legal-move mask or a full test against the existing solver. All 27,185
recorded test moves were present: **100% target coverage**, with about 29 moves
per position. Targets were never inserted to improve coverage.

| Test positions | Model top-1 | Uniform top-1 | Model NLL | Uniform NLL |
| --- | ---: | ---: | ---: | ---: |
| All players, 300 games | 14.38% | 4.47% | 3.8939 | 3.2772 |
| Selected versions, 69 games | 14.80% | 4.21% | 3.8592 | 3.3158 |
| Selected versions, ply >= 20 | 9.01% | 4.45% | 4.2517 | 3.2810 |

The selected-version NLL delta is **+0.5434**, bootstrap 95% interval
**[+0.4189, +0.6656]**. After ply 20 it is **+0.9707**, interval
**[+0.8478, +1.0932]**. The model ranks the demonstrated move better than uniform
but assigns probability poorly across the full distribution, consistent with
overconfident errors. The stronger baseline changes the assessment: the raw
policy is not yet supported as an improved probability prior for imitation.

Use the action model first as a candidate ranking heuristic, or calibrate its
temperature/uniform mixture using validation data before a search-prior trial.
Matching demonstrations does not directly measure move quality; alternative
good moves can differ from the recorded action. Validation-based calibration
and fresh arena games are necessary to test practical value.

Audit source: `move_policy/audit.py`; job **3359785** completed successfully in
56s and all seven policy tests passed. Results are mirrored locally at
`data/move-policy/observation-policy-cpu-v1/geometry_audit.json`.
No model weights were retrained or tuned during this audit.

## Interpretation and next experiment

Prioritize a conservative board-belief weighting experiment. Keep a probability
floor or uniform mixture so low-ranked candidates retain support. For the action
model, start with ordering or validation-calibrated probabilities. Compare each
change separately, then together, against the existing bot at equal total
thinking time, including model inference and weighting overhead.

All intervals above resample whole test games, paired between learned and uniform
scores, with 2,000 replicates and fixed seed 20261208. They quantify uncertainty
over these sampled games conditional on this one trained seed; they do not cover
training-run variability, new opponents, or arena Elo. The test splits were
used diagnostically here, not to choose new model settings or mixture weights.
