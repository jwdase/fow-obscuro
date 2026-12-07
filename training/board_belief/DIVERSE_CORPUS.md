# Diverse replay corpus

**Completed and independently verified: 3,000 new, unique games from 64 teams
and 529 known team/version combinations.** Dates span September 27–December 6,
2026. All 200 previously inspected game IDs and complete move sequences were
excluded. Six duplicate sequences were skipped while accepting the 3,000 games.

## Corpus and holdouts

| Partition | Games | Creation dates (UTC) |
| --- | ---: | --- |
| Training | 2,400 | Sep 27 – Dec 5, 03:19 |
| Validation | 300 | Dec 5, 03:27 – Dec 6, 10:49 |
| Test | 300 | Dec 6, 10:54 – Dec 6, 22:54 |

Median game length is 73 plies; the longest is 443. Length bins contain 624
games at 20–39 plies, 1,071 at 40–79, 1,013 at 80–159, and 292 at 160+.
Results include 1,494 White wins, 1,351 Black wins and 155 draws. The sample
covers 11 ISO weeks and is weighted toward the more active recent weeks.

The catalog queries oldest/newest matches per team and sampled historical upload
versions, then balances primary teams, version numbers, ISO weeks and game-length
strata. Staff-only reference matches are placed in the reserve. This is a bounded
diversity sample rather than a uniform sample of the whole archive.

A bot version means an uploaded revision within one team, not another player or
a globally shared engine version. Later uploads can improve, regress or repeat
the same behavior. The corpus retains the actual versions that played each game;
today's ratings are not assigned to old versions.

Frozen chronological split: oldest 80% train, next 10% validation, newest 10%
test, by game creation time. These new holdouts have not been used to evaluate
models. Candidate preprocessing must honor `splits.json` via `stream_data --splits`.

Working checkout: `/data/scratch/hcs/fow-obscuro`, branch `hs/board-belief-prior`.
Working corpus: `/data/scratch/hcs/fow-obscuro-data/replays-diverse-3000`.
The original `/data/pulkitag/misc` filesystem and AFS home quota were full, so
collection uses scratch as a working cache and mirrors compressed originals
and metadata to local Git-ignored `data/` for durability. Code is preserved in
GitHub. Scratch is not the sole retained copy.

## Verification and copies

Slurm collection job `3341324` completed successfully in 23m13s (1 CPU,
4 GiB allocation). Independent verification job `3342683` completed in 27s.
Every raw replay checksum, sequence identity, actor/version metadata, split
membership and chronological boundary passed validation. The same checks passed
again against the local mirrored copy. There are zero overlaps with previous
game IDs or move sequences and no unknown version labels.

Six collection
unit tests passed locally, including identity/version filtering, chronological
holdouts, balanced selection, prior-game exclusion and interrupted-log resumption;
the initial four checks also passed in the collection job.

The local mirror is `data/board-belief/replays-diverse-3000/`; its archive is
`data/board-belief/replays-diverse-3000.tar.gz` (13,527,266 bytes). Raw compressed
replays alone occupy 9,036,397 bytes; their uncompressed JSON occupies 71,810,615
bytes. The archive also contains query caches, source provenance and manifests.

Archive SHA-256:
`4541969ca0ba8a9b1068fa5df7fa50612f0a0f9d462bc2460397b872cb53b785`

Manifest SHA-256:
`4c5aff64251218c9ba05970091c4c5b7751c56bbea2ab9cf460319dab8ffb46f`

Only raw replays and metadata were collected here. No expanded candidate corpus
or new training is included in this step. Use the frozen `splits.json` when
building 60,000-position candidate shards. Observations, own moves and labels
remain subject to the causal-input rules in `AGENTS.md`.
