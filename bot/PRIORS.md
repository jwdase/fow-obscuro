# Native learned priors

Both validation-selected offline models are optional C++ search guidance.
The playing process needs no Python, PyTorch, ONNX or BLAS. Search defaults
remain prior-disabled when no model arguments are supplied.

## Enable the models

On Linux, build with `bash bot/build.sh`. Run from the repository root:

```bash
bash bot/run.sh \
  --belief-model "$PWD/data/native-priors-v1/board.fowmodel" \
  --action-model "$PWD/data/native-priors-v1/action.fowmodel"
```

The local Git-ignored native artifacts are in `data/native-priors-v1/`.
Together they occupy about 6.4 MiB. `manifest.json` records selected checkpoint
hashes, epochs, training protocols and exported-file hashes. Files are versioned,
shape-checked, float32, little-endian and protected by CRC32.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--belief-model PATH` | off | Full-history board scorer |
| `--action-model PATH` | off | Current-observation action scorer |
| `--belief-prior-mix` | 0.25 | Learned share in the hypothesis-proposal mixture |
| `--belief-prior-temperature` | 1.0 | Temperature over proposed distinct board scores |
| `--belief-prior-pool` | 1024 | Maximum uniformly proposed states per setup |
| `--prior-budget-fraction` | 0.10 | Maximum share of remaining search budget for proposal scoring, at most 0.25 |
| `--action-prior-mix` | 0.10 | Learned share of the root exploration prior |
| `--action-prior-temperature` | 2.0 | Soften action probabilities before mixing |

Mixtures must be in [0,1), preserving a uniform component. Zero mixtures skip
on-clock inference and use the original sampling/exploration path. Temperatures
must be positive and proposal pools accept 2..60,000. These are conservative
initial engineering settings, not calibrated or Elo-optimized. The models can
be enabled independently.

## Search integration

The board model advances its GRU for **every** observation, including those on
opponent turns. The move feature is populated only when we made the preceding
move. Its inputs match the causal observation/own-move prefix used in training.

When the solver needs additional root hypotheses, it draws a bounded uniform
proposal pool from the existing belief set, scores distinct board placements,
and mixes learned board probabilities with uniform state probabilities.
Learned board mass is divided among castling/en-passant variants sharing that
placement. A weighted random order without replacement determines which new
roots get evaluated first. Unscored states remain available for uniform sampling.

This is **guided sampling of new subgame roots**. It does not replace the full
belief tracker with a learned posterior, prune/inject tracker states, change
the 60,000-state cap, reweight retained subtrees, or modify KLUSS/Resolve/Maxmargin
root weights and alternate values. When retained roots already cover the current
infoset, no additional board scoring is needed. This limited interface makes the
first experiment independent of more substantial changes to the solver.

The action model scores actions supplied by the bot's current belief state or
observation fallback. It uses only the current observation and player color.
Scores are softened, normalized and mixed with uniform, then multiply the
current own infoset's PUCT bonus by `number_of_actions * probability`. Inference
runs once per turn. It does not replace CFR regrets/strategies, select the final
move directly, or guide other infosets or the opponent. Existing legality checks,
purification and fallback remain active.

All inference is charged to the move budget. Proposal scoring stops at its
deadline, leaving the uniform tail available. History updates and action scoring
are deducted before assigning remaining search time. `prior use:` stderr lines
report scoring, history and action time; protocol stdout is unchanged. Invalid
requested models fail before `ready`. Runtime inference errors disable that
model or fall back to uniform sampling.

## Export, verify and package

Use the existing training environment via Slurm:

```bash
sbatch training/native_priors_csail.sbatch
```

The workflow exports the selected board epoch-1 and action epoch-19 checkpoints,
verifies C++/PyTorch parity on real histories, builds the bot and checks engine
rules/CFR, then plays short referee games and rebuilds/plays the model-enabled
archive. The referee's isolated `fow-tests` environment is outside scratch; the
training environment is not modified. No environment is needed at bot runtime.

Using the mirrored local artifacts:

```bash
python3 scripts/package.py \
  --belief-model data/native-priors-v1/board.fowmodel \
  --action-model data/native-priors-v1/action.fowmodel \
  --out dist/fow-priors.zip
```

The archive contains native weights under `models/` and configures `run.sh` to
enable them. It builds offline with the course C++20 compiler. Supply either
model flag alone for that variant, or neither for the baseline. Weight files
are never committed or automatically bundled merely because they exist under
`bot/`. Nothing is uploaded to the server by this workflow.

For arena ablations, use the same binary, clocks, evaluator and opponents:
neither model, board only, action only, both. A packaged model-enabled bot can
be disabled with both zero-mixture flags. Include inference overhead in total
thinking time. These integration checks do not establish an Elo improvement.
