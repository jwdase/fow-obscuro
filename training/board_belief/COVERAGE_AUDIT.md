# Full-game coverage audit: 2026-12-06

**Use the normal 60,000-position cap for the next offline pilot.** The 2,048 cap
used to make the smoke test cheap discards too many true boards, particularly
after the opening. Even 60,000 retains the true board on only 88% of decisions
in this sample, so coverage must remain a separate metric from conditional
ranking accuracy. No tracker or playing-bot behavior was changed by this audit.

## Setup and validation

- 24 complete public-server games, using the downloader's fixed selection of
  recent games with at least 20 plies. This is not a random archive sample.
- Games range from 20 to 123 plies, totaling 1,709 decision plies per seed.
- Seeds 17 and 31, both player perspectives: **3,418 decisions and 96 traces per
  cap**, repeated at 2,048 / 8,192 / 60,000 positions. The final terminal frame is
  excluded because no further decision is made there.
- Labels are compared against candidates only after each normal tracker update;
  they never enter its update or sampling functions. A test changes every label
  and verifies identical candidate sets.
- **12 tracker/audit tests passed.** All **617** decision examples from the
  original pilot exactly matched this audit's corresponding seed-17 prefix in
  true-board membership, candidate count, and approximation status.
- All Slurm tasks completed successfully. Build/tests: `3339896`; cap array:
  `3339898_0`, `_1`, `_2`; report: `3339930`.

Coverage means membership of the actual **board placement**, merging variants
that differ only in castling rights or en-passant state. The cap applies to full
tracker positions, so the number of distinct board placements may be smaller.

## Coverage

| Position cap | Overall | Plies 0–39 | Plies 40–79 | Plies 80–119 | Never lost, side/seed traces |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | **62.14%** | 73.04% | 45.30% | 58.30% | 30 / 96 |
| 8,192 | **71.80%** | 81.49% | 59.04% | 63.40% | 40 / 96 |
| 60,000 | **88.03%** | 93.16% | 82.01% | 81.91% | 61 / 96 |

Phase denominators are 1,858 / 1,084 / 470 decisions respectively. There are only
**six** decisions at ply 120+, from one game repeated across seeds: too few for
a useful late-endgame conclusion. Later bins contain only games that lasted
that long. Turns within games and repeated seeds are correlated.

Overall coverage by seed was 60.91–63.37% at 2,048; 70.33–73.26% at 8,192; and
87.13–88.94% at 60,000. Coverage at the final decision of each player trace was
57.29%, 61.46%, and 78.12% respectively.

**There were no missing true boards while the tracker was still exact.** Every
observed transition from present to absent coincided with a capping/subsampling
update: 87 / 69 / 47 loss events at the three caps. Thus this sample points to
uniform subsampling, rather than an observed pre-cap rules/filtering failure.
Recovery was invoked 104 / 49 / 9 times respectively. A board can later reappear,
so decision coverage and the fraction of traces that never lose it differ.

## Runtime and memory

| Cap | Mean update | p95 update | Maximum update | Slurm elapsed, 2 CPUs |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1.10 ms | 6.14 ms | 58.45 ms | 20 s |
| 8,192 | 2.95 ms | 13.11 ms | 201.39 ms | 35 s |
| 60,000 | 15.81 ms | 42.13 ms | **2,514.56 ms** | 1m52s |

Times measure one observation update, not an entire bot turn. Explicit audit
comparison/serialization time is measured separately. Measurements include
normal scheduling and contention under the two-core audit workload.

The largest spike was Black at ply 105 in game `z5kvpdnw`, seed 31: the tracker
generated 2,692,852 successor positions before filtering/capping. The other seed
took 2.46 s at the same decision. This tail matters for future online clock
management even though the typical update is inexpensive. The 60,000-cap Slurm
task reported about 675 MiB peak RSS; the largest individual bridge-process peak
was about 351 MiB.

## Storage

These are candidate-array volumes for all 24 games **and both seeds**, excluding
history, labels and other training metadata. Gzip estimates use 384 periodic
full-array samples per cap; they are estimates, not written datasets.

| Cap | Full candidate arrays, compact JSON | Estimated gzip | Stored summary traces |
| ---: | ---: | ---: | ---: |
| 2,048 | 114.7 MiB | 8.4 MiB | 205 KiB |
| 8,192 | 319.1 MiB | 21.1 MiB | 209 KiB |
| 60,000 | 1,307.4 MiB | 84.7 MiB | 212 KiB |

For a larger training set, generate/cache candidates selectively and use sharded
or streamed loading. The current smoke trainer decodes every candidate into
in-memory tensors, so compressed disk size is not a training-memory estimate.

## Artifacts and next step

Cluster: `/data/pulkitag/misc/hcs/fow-obscuro-data/audits/coverage-3339898/`.
Local Git-ignored cache: `data/board-belief/coverage-3339898/`.
Each cap includes configuration and hashes, resumable per-trace summaries,
timings, coverage/loss events, failures (empty), and source snapshots.
`REPORT.md` and `comparison.json` combine the three caps.

For the next training experiment, keep the 60,000 cap, stream training candidates,
compare full-history against current-observation-only models, and use a larger
independent game holdout. Report missed targets as failures separately from
conditional ranking metrics. Improving retention/proposing additional boards
remains necessary to address the missing 12%; simply fitting the ranker better
cannot recover an absent candidate.
