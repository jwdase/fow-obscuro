# fow-obscuro

Optional learned priors now run natively in C++: see
[model integration and packaging](bot/PRIORS.md). The baseline remains available
without model flags; model-enabled archives are produced explicitly.

A Fog-of-War (FoW) chess bot for the MIT 6.7980 challenge, built on **basic
Obscuro-style subgame solving** (Zhang & Sandholm, *General search techniques without
common knowledge for imperfect-information games, and application to superhuman Fog of
War chess*, arXiv:2506.01242v2), plus a local arena that reproduces the course
server's match conditions.

This file records everything done so far (last updated 2026-12-04): the rules as
implemented, what the paper claims, how the bot maps onto it, how it was tested, every
game played, the bugs fixed along the way, and what is still open.

**Contents:** 1 Status · 2 Constraints and spec · 3 Game rules · 4 Protocol and server ·
5 The Obscuro paper · 6 The bot · 7 Build and environment · 8 Arena · 9 Opponent:
hacosi/fowchess · 10 Verification · 11 Results · 12 Submission archive · 13 Bugs fixed ·
14 Limitations and open questions · 15 Next steps · 16 Development log

## 1. Status

| Part | State | Evidence |
| --- | --- | --- |
| Rules engine (C++20, bitboards) | done | agrees with python-chess and the referee on 48,502 positions and 1,569,927 moves |
| Belief set P | done | true position never lost in 30 random games (1,289 plies) |
| Subgame solver: KLUSS + PCFR+ + one-sided GT-CFR + purification | done | CFR self-test reaches known equilibria; 46 arena games without an illegal or fallback move |
| Material leaf evaluator | done | **the evaluator in the upload, and in every match in section 11** |
| Stockfish 19 depth-1 leaf evaluator | built and measured, **not shipped** | builds offline; 11.6× fewer expansions for 35× more CFR passes; 98.5 MB net is too big to upload (sections 11.4, 14) |
| Arena around the official referee | done | 180+2 and 180+3, 2 cores a game, 4 GiB watchdog |
| Clock management for any `base + increment` | done | reads the header; 0 forfeits; see section 11 |
| Memory inside 4 GiB | done | worst peak 982 MiB of 4 GiB over 72 games; pools clamped before allocation (section 11.3) |
| Clock never forfeits | done | 0 of 2,320 moves over budget; worst game still had 35.6 s left (section 11.3) |
| Match vs `hacosi/fowchess` | done | 95.8% at 180+3, 100% at 180+2, 24 games each (section 11.1) |
| Upload ZIP + local validation | done | `dist/fow-obscuro.zip`, 11 entries, 30 KiB; server procedure reproduced end to end (section 12) |

## 2. Constraints and spec

### What the server grants (starter kit `README.md` and the Submit page, read 2026-12-04)

| Resource | Limit |
| --- | --- |
| CPU | **2 physical cores / 4 hardware threads**, shared by both bots of a game; the opponent is paused on our turn |
| Memory | **4 GiB per bot**, including the writable workspace (768 MiB) and `/tmp` (128 MiB), both of which are RAM |
| Game clock | **180 s + 2 s per move** (the Submit page's "3 minutes + 2 seconds per move") |
| Initialisation | 15 s for `ready`, before the clock starts; 10 s of sandbox setup before that |
| Build (`build.sh`) | 5 minutes, 2 cores, **no network** |
| Processes | 64, and the whole tree is frozen between turns |
| Upload | 128 MiB compressed, 512 MiB expanded, 10,000 entries; `run.sh` at the archive root, no symlinks |
| Runtime | Linux amd64, Python 3.14.8, g++ 12.2 (C++20), rustc 1.85.1, CPU PyTorch/JAX/ONNX Runtime 1.24.2 |

Timeouts and confirmed out-of-memory kills are **losses** in rated games (warnings in
validation only), so the clock and the 4 GiB are hard constraints, not targets.

**On the time control.** The course materials say 180+2. This bot no longer assumes
either number: it reads `base` and `increment` from the protocol header and manages its
clock from them (section 6), and it was profiled at both **180+3** (asked for) and
**180+2** (what the Submit page states) — section 11.

The earlier 1 s-per-move figure in this file was a deliberate experiment, not a server
limit: it measured how far basic subgame solving gets in a second. All runs from
2026-12-04 on let the bot use its real clock.

The spec this implementation follows:

* Start each subgame from a **uniform policy** over all moves (policy₁).
* Grow and solve the tree to **depth n = 8** using regrets (CFR), with Stockfish
  evaluating the leaves, to get policy₂; expand again under policy₂ to get policy₃; and
  so on until time runs out.
* Keep the perfect-information games (concrete positions) in Γ and reuse them, once
  expanded, to evaluate positions and moves.
* Leaf evaluation: **Stockfish at depth 1**.
* No optimisations such as forced-move shortcuts or splitting time between trees or
  moves.
* Final code in C++ or Rust. C++20 was chosen because g++ 12.2 is the course compiler;
  Python is used only for tooling.
* A local arena for two bots, with the arena on a different core from the bots, and a
  match against `git@github.com:hacosi/fowchess.git`.
* An earlier, unrelated repository (`~/projects/fog-of-war`, a hidden-board predictor)
  was set aside ("ignore previous implementation"); nothing here depends on it.

## 3. Game rules as implemented

Sources: the rules tab of <https://www.mit.edu/~6.7980/fow/?tab=rules> (a JavaScript
app, so the rules text was read from its JS bundles) and the course starter kit
(<https://www.mit.edu/~6.7980/fow/starter/starter.zip>). Its `referee/referee.py` runs
every arena game and is the reference the C++ engine is tested against.

* **Goal:** capture the enemy king. There is no check or checkmate; any pseudo-legal
  move is allowed, including one that leaves your own king attacked.
* **Leaving your king capturable loses at once.** The referee ends the game as soon as
  the side to move could capture the enemy king; the capture itself is never played.
  Arena summaries report this as `King capturable [X lost]`.
* **Castling** has no attack tests (python-chess pseudo-legal castling): you may castle
  out of, through or into attacked squares; castling into attack then loses. Castling
  rights and empty squares between king and rook are required as usual.
* **En passant and promotion** work as in chess; promotion is to q, r, b or n.
* **No stalemate:** a side with no move loses.
* **Automatic draws:** threefold repetition and the 50-move rule (100 plies without a
  capture or pawn move). The repetition key is the board, the side to move, the clean
  castling rights, and the en-passant square only when an en-passant capture is
  possible. There is **no** insufficient-material draw. The referee checks, in order:
  king capturable, threefold, 50-move, no moves.
* **Game length:** the arena draws a game at 1,000 plies (the referee's `max_plies`).
* **Visibility:** each side sees its own pieces, every square one of its pieces can
  move to (pseudo-legal destinations), and the en-passant victim square when it can
  capture en passant. So captures reveal enemy pieces; a pawn sees the square ahead
  only when it is empty (a blocking piece stays hidden), and sees a diagonal only when
  there is something to capture there.
* **Observation string:** 64 characters in the order a1, b1, …, h8; uppercase is white,
  lowercase is black, `-` is a visible empty square, `?` is hidden. White's first
  observation is
  `RNBQKBNRPPPPPPPP----------------????????????????????????????????`.

## 4. Protocol and server

One persistent process per game:

```
<- fow
<- w 180 2          colour, base seconds, increment seconds
-> ready            within 15 s; initialisation is not on the clock
<- (64 chars)       observation before every ply, sent to both players
<- 180.000000000    remaining seconds, sent only to the player to move
-> move e2e4        promotion: move e7e8q
```

* Any other stdout line, including a blank line or a second `ready`, forfeits the
  game; stdout is limited to 4 KiB per line and 1 MiB per game. Diagnostics go to
  stderr, and the replay keeps its last 16 KiB.
* The bot's whole process tree (threads and child processes) is paused after `ready`
  and after each move, and resumed on its turn. Observations that arrive meanwhile are
  buffered and delivered on resume. Pausing is not charged to the clock.
* Runtime: Python 3.14.8, NumPy 2.3.5, python-chess 1.999 (chess 1.11.2), PyTorch,
  JAX, ONNX Runtime 1.24.2, g++ 12.2.0 (C++20), rustc 1.85.1.
* Sandbox: the two bots of a game share 2 physical cores (4 hardware threads); 4 GiB
  per bot; 64 processes; 768 MiB workspace; 128 MiB `/tmp`; 5-minute build
  (`build.sh`); no network.
* Upload: 128 MiB compressed, 512 MiB expanded, 10,000 entries; `run.sh` at the
  archive root, `build.sh` beside it, no symlinks. The server invokes both with Bash,
  so neither needs its executable bit (section 12).
* Everything above is checked locally by `scripts/validate_submission.py`, which
  repeats the server's own validation: unpack, build on 2 cores inside 5 minutes, then
  one game against `baseline.py` in each colour under the 4 GiB watchdog.

## 5. The Obscuro paper: method and claims

### Setting

In FoW chess an infoset (the positions a player cannot tell apart) often holds about
10⁶ positions and can reach 10⁹; common-knowledge sets can reach 10¹⁸, so methods that
enumerate common knowledge are out. Obscuro keeps no full-game blueprint: its
"blueprint" is the strategy from its previous move's search.

### Per-move loop (Sections 3.1–3.5, Appendices C.3–C.8)

1. **Subgame construction (KLUSS).** Maintain P (every position consistent with our
   observations) and the previous tree Γ̂. The subgame holds our infoset I and every
   opponent infoset J that touches I (order-2 knowledge-limited *unfrozen* subgame;
   ZS21's 1-KLSS froze those J). If I has fewer than MinInfosetSize = 256 nodes, more
   positions are sampled from P; a new sample s is its own opponent infoset J = {s}
   (the opponent is assumed to know everything) with alternate value min(ṽ(s), v\*).
2. **Gadget root.** *Resolve*: chance picks J with α(J) = ½(y(J)/Σy + 1/m), and the
   opponent may enter or take J's alternate value. *Maxmargin*: the opponent picks J.
   The two are mixed by p_max. Alternate values are v_alt(J) = u(x, y | J) − ĝ(J): J's
   value under the previous profile minus an estimate ĝ of the "gift" the opponent gave
   to get there.
3. **Equilibrium:** PCFR+ (predictive CFR+) in sequence form; the **last iterate** is
   played, not the average.
4. **Expansion: one-sided GT-CFR.** Each step one player (alternating) explores with ½
   uniform over its current support + ½ PUCT argmax of q + C·σ·√N(I)/(1 + N(I,a))
   (C = 1, two prior samples −1 and +1); the other plays its CFR strategy. The leaf
   reached is expanded and all its children are evaluated with **one Stockfish depth-1
   MultiPV call**. One CFR thread runs alongside the expansion threads.
5. **Purification:** in the Maxmargin regime, mix over at most 3 actions that have
   stayed in the support; otherwise play the top action.

### Theoretical claims

* **KLSS and KLUSS are not safe in the worst case** (they can increase
  exploitability). The paper's case for them: KLSS is often safe in practice (ZS21);
  KLUSS beat KLSS in their ablation; without a full-game blueprint some subgame solving
  is unavoidable; and KL(U)SS is the only variant both somewhat game-theoretically
  motivated and computationally feasible in FoW chess.
* **Theorem 1:** for any ε > 0 the *average* strategy profile of one-sided GT-CFR
  eventually converges to an ε-Nash equilibrium of any finite two-player zero-sum game.
  (Proof idea: the tree eventually stops growing and CFR converges on the expanded
  tree; any node still unexpanded is reached with asymptotic probability 0 by both
  players, since otherwise it would have been expanded, so best-response values there
  match the full game.)
* **Last iterate:** PCFR+ is proven to converge only on average. Obscuro plays the last
  iterate because the stopping time is already slightly random (which mixes the last
  few iterates) and PCFR+ is conjectured to converge in the last iterate; the measured
  last-iterate Nash gap was about half a pawn.

### Experimental claims

Ablations ran at 5 s per move; the human matches at 3+2 on a 6-core Intel i5 desktop.

| Experiment | Result |
| --- | --- |
| vs ZS21, the previous best FoW AI (1,000 games) | 85.1% (+834 =33 −133) |
| vs humans rated 1450–2006 on chess.com (100 games) | 97% (+97 =0 −3) |
| vs the #1-ranked FoW player, rated 2318 (20 games) | 80% |
| Ablation, Obscuro vs itself with purification off (1,000 games) | 70.2% |
| … KLUSS off, i.e. 1-KLSS (1,000 games) | 58.0% |
| … one-sided GT-CFR off, i.e. two-sided (10,000 games) | 53.3% |
| … non-uniform Resolve prior off (10,000 games) | 53.3% |
| Two-sided GT-CFR with all four off, vs ZS21 (1,000 games) | 72.6% |
| Obscuro vs itself with a material + visible-squares eval (1,000 games) | 81.9%; that weaker version still scores 55.0% vs ZS21 |
| Time scaling: each doubling of time per move (10,000 games each) | 52.3–56.7%; 1 s vs ½ s 54.0%; 2 s vs 1 s 53.7% |

The time-scaling fractions are garbled in the PDF's text layer (1/8 s reads as "18 s");
the reading above is 1/16, 1/8, …, 16 s.

## 6. The bot

### Layout

```
bot/                        the submission folder (run.sh + build.sh at its root)
  build.sh                  builds fow_bot (and Stockfish only if WITH_STOCKFISH=1)
  run.sh                    entry point: exec ./fow_bot "$@"
  src/chess.{h,cpp}         FoW rules engine                       (151 + 581 lines)
  src/belief.{h,cpp}        belief set P                           ( 64 + 317)
  src/eval.{h,cpp}          leaf evaluators: Stockfish, material   ( 65 + 298)
  src/solver.{h,cpp}        KLUSS + PCFR+ + one-sided GT-CFR       (191 + 844)
  src/main.cpp              course stdin/stdout protocol           (280)
  src/selftest.cpp          engine, belief and CFR self-tests      (285)
  third_party/stockfish/    unmodified Stockfish 19 source (NNUE net not downloaded yet)
referee/                    course starter kit: referee.py, baseline.py, uniform_random.py,
                            STARTER_README.md, licence files (all unmodified)
arena/arena.py              many-game runner around the official referee (383 lines)
tests/fow_reference.py      FoW rules restated on python-chess (reference for the engine)
tests/gen_vectors.py        random games -> test vectors (moves, observations, next states)
scripts/setup_stockfish.sh  fetch the NNUE net, build Stockfish and fow_bot
scripts/vs_fowchess.sh      build and play hacosi/fowchess
scripts/robustness.sh       arena sweep vs baseline, uniform random and self-play
scripts/package.py          source-only upload ZIP -> dist/fow-obscuro.zip
results/                    arena runs (section 11)
build/                      fow_selftest, vectors.txt
```

### How a move is chosen

`Solver::choose` follows the paper's five steps. A CFR thread and an expansion thread
share the tree: the paper's "one CFR thread plus expansion threads", with one expander
on our two cores.

1. **Subgame construction (KLUSS, Sec. 3.1, App. C.6).** From the previous move's tree
   Γ̂ we keep the nodes two plies down that match our real observation sequence (our
   infoset *I*) together with every node in an opponent infoset *J* touching *I*, with
   their subtrees and leaf values. If *I* has fewer than `--min-infoset` nodes we
   sample more positions from P. The opponent is assumed to have perfect information at
   a new sample (`J = {s}`, alternate value `min(ṽ(s), v*)`). The root is a
   Resolve/Maxmargin gadget: alternate values `u(x, y | J) − ĝ(J)` from the old profile,
   Resolve prior `α(J) = ½(y(J)/Σy + 1/m)`, and the opponent's distribution over J is
   `p_max·α(J)·enter(J) + (1 − p_max)·maxmargin(J)`, where `p_max` is the largest
   Resolve enter probability (Fig. 10).
2. **Equilibrium (Sec. 3.2).** Alternating PCFR+ in sequence form over the game tree,
   pruning zero-reach opponent branches; the last iterate is the strategy. **Every
   infoset starts uniform** (the spec's policy₁; the paper instead starts at the
   heuristic's best child, available as `--best-init`). Retained infosets also restart
   uniform each move (`--warm-start` keeps their regrets).
3. **Expansion (Sec. 3.3, App. C.4).** One-sided GT-CFR: the exploring player
   alternates each step and plays ½ uniform-over-support + ½ PUCT
   (`q + C·σ·√N(I)/(1+N(I,a))`, C = 1, two prior samples ±1); the other plays its
   current PCFR+ strategy. The reached leaf is expanded **only if it is fewer than
   `--max-depth` = 8 plies below the root**; all its children are added and evaluated
   with **one leaf-evaluator call** (Stockfish depth-1 MultiPV, App. C.5), mapped to
   [−1, 1] with `tanh(cp/600)` as in ZS21. Moves that leave our king capturable are
   terminal losses.
4. **Repeat** until 85% of the budget; CFR alone runs to the end.
5. **Move selection (Sec. 3.5, App. C.8).** In the Resolve regime (`p_max > 0`) the top
   action is played; in the Maxmargin regime (`p_max = 0`, every margin non-negative) we
   mix over up to 3 actions that stayed in the support since half the budget.

The spec's policy₁ → policy₂ → … loop is continuous rather than in rounds: every CFR
iteration produces the next policy, and the expansion thread always explores under the
current one. A typical move in the fowchess match ran about 1,000 CFR iterations
alongside about 14,000 leaf expansions (section 11).

### Spec, paper and this bot

| Item | Paper | Spec | This bot |
| --- | --- | --- | --- |
| Policy at a new infoset | heuristic's best child | uniform | uniform (`--best-init` for the paper's) |
| Tree depth | grown by GT-CFR, no fixed cap | n = 8 | expansion capped at 8 plies below the root |
| Leaf evaluation | Stockfish 14, depth 1, MultiPV | Stockfish depth 1 | Stockfish 19 depth-1 MultiPV (built and measured, too large to upload); material evaluator in the submission and in every match of section 11.1 |
| Equilibrium | PCFR+, last iterate | regrets | PCFR+, last iterate |
| Expansion | one-sided GT-CFR | expand under the current policy | one-sided GT-CFR |
| Γ between moves | previous tree kept | keep the perfect-information games | previous tree's positions, subtrees and values kept |
| MinInfosetSize | 256 | – | 64 (`--min-infoset`) |
| Time management | forced moves etc. | none | no forced-move shortcuts; the clock itself is managed (section 6), `--budget S` for a flat one |
| Threads | 1 CFR + several expanders, 6-core CPU | 2 cores | 1 CFR + 1 expander |
| Purification | yes | – | yes (`--no-purify` to disable) |

### Module notes

**`chess` — rules engine.** Bitboards with magic tables for sliding attacks (found by
a Stockfish-style seeded search). A `Move` is 16 bits (`from | to<<6 | promo<<12`).
`make_move` copies python-chess's push semantics exactly: the en-passant square is set
after every double push, castling rights are cleared when a corner square is moved from
or captured on and when the king moves, and the halfmove clock is kept. Also provided:
visibility (`visible_mask`), observations (`make_obs`, `parse_obs`, `obs_hash`),
`consistent(position, colour, observation)` (cheap content checks first, then
visibility), a Zobrist `pos_hash` (en passant only when capturable), and FEN for
Stockfish (castling only when king and rook are home; en passant only when capturable).

**`belief` — the set P.** P holds every position consistent with our observation
history, deduplicated by hash.

* After our move: apply it to each position and drop those where it isn't a generated
  move, where it leaves our king capturable, that contradict the new observation, or
  where the opponent would have no move (the game would have ended).
* After the opponent's move: expand each position by every opponent move. A cheap
  pre-filter first requires our pieces to match the observation (except on a capture
  square, with en passant handled); then the move is made, positions where we could now
  capture the opponent's king are dropped (the referee would have ended the game),
  consistency is checked and duplicates removed.
* Our own castling rights are tracked exactly.
* P is exact up to `--belief-cap` (60,000) positions, then uniformly subsampled; logs
  mark such a set `|P|=N~`.
* If P becomes empty (only possible after subsampling), it is rebuilt from the current
  observation and the opponent's known material by constrained rejection sampling:
  hidden squares directly ahead of our pawns must be occupied, hidden pawn-capture
  squares must be empty, en-passant candidates and the opponent's castling rights are
  allowed when their pieces are home, and positions where the side to move could
  capture a king or that contradict the observation are rejected. A single plausible
  board is the last resort.
* Cost: about 0.3 µs per position update in the belief test, about 0.27 s per move at
  the 60,000 cap.

**`eval` — leaf evaluators.** Each call evaluates all children of one node and returns
values in [−1, 1].

* `StockfishEvaluator` starts Stockfish once (fork/exec over pipes, in the bot's process
  group so the server's pause covers it) with `Threads 1`, `Hash 16` (`--hash`) and
  `MultiPV 256`. Each expansion sends `position fen …` and `go depth 1` and reads every
  `info … score cp|mate … pv <move>` line until `bestmove`. Centipawns map to
  `tanh(cp/600)` and mates to ±1. FoW moves Stockfish does not list (for example
  castling out of or through check) are evaluated by a separate search on the child,
  negated. A 0 cp score where the side to move has no move that keeps its king safe (a
  chess stalemate) is a FoW loss for that side, so it scores +1 for the mover. If
  Stockfish fails, the evaluator falls back to material. **Verified against a real
  Stockfish 19 binary** over 24 games (section 11.4); not in the upload, because the
  net is 98.5 MB and the sandbox has no network.
* `MaterialEvaluator` (log name `material-qsearch`; selected by `--eval material`, or by
  `auto` when no Stockfish binary is found): material (100/320/330/500/900) plus a
  capture-only quiescence search to depth 6, mapped with the same `tanh(cp/600)`.

**`solver`.** Pools for nodes, infosets and actions are allocated up front but left
untouched until used (`--node-cap` 3M nodes, 400k infosets, 10M actions), so unused
capacity costs no memory. Each node stores its full position, both players' infoset
keys, its value and a contiguous block of children. An infoset key is a hash chain over
(previous key, own move or none, observation hash), so two nodes share an infoset
exactly when the player has made the same moves and seen the same observations. Values
are stored from our point of view. The CFR thread and the expansion thread share the
tree without locks: relaxed atomics for floats, release/acquire on node flags (children
and infoset are written before `F_EXPANDED` is released). CFR credits a leaf's value to
the player's last sequence, visits all of its own children, prunes opponent actions
with zero probability, and updates infosets bottom-up (reverse first-visit order) with
PRM+: `R ← max(0, R + r)`, prediction `r`, strategy ∝ `max(0, R + r)`. The gadget's
Resolve enter/exit and Maxmargin choices are PRM+ too.

**`main` — protocol.** The header (`w 180 2`) gives the colour, the base time and the
increment; anything unparsable falls back to 180+2, so an odd header still plays a sane
clock. Observations are queued and processed when the clock line arrives, so belief
updates are charged to our own turn, as on the server.

*Clock management.* Each move gets

```
budget = 0.90 * increment + max(0, clock - 6) / 30          (--inc-use, --reserve, --horizon)
```

capped by three floors that make a forfeit arithmetically impossible: half of what is
left, a quarter of what is left above a second, and 0.25 s always kept back. Spending
less than the increment every move means the clock cannot erode: it settles at
`6 + 3 * increment` seconds (15 s at 180+3, 12 s at 180+2) however long the game runs,
which a 500-move simulation and the games in section 11 both confirm. `--margin`
(`max(0.06 s, 2% of the budget)`) is held back for I/O and for the last CFR iteration,
and the belief update is charged inside the budget. `--budget S` overrides all of this
with a flat S seconds a move, which is how the 1 s experiments were run. The chosen
move is checked against the legal moves of a position in P (or of the observation if P
is empty); if it is not legal, a fallback move is played and the retained tree dropped.
Each move writes one line to stderr, for example (wrapped here):

```
ply 52 d1d5 |P|=10 roots J=15 (kept 15, ours kept 15, new 0) nodes 1404581 infosets 16904
exp 53680 (fail 7217) depth 8 iters 551 resolve pmax 0.62 v*=0.997 q=1.000 p=1.00 sup 1 |
belief 0.000s setup 0.029s search 0.898s total 0.927s clock 207.7
```

That is: ply and move; belief size (`~` = subsampled); root opponent infosets (kept
from Γ̂, ours kept, newly sampled); tree nodes and infosets; expansions (failed
expansion steps); deepest ply reached; CFR iterations; gadget regime and `p_max`;
`v*`; value of our infoset (`q`); probability of the played move (`p`); purified support
size; time split; clock left.

### Choices where the paper or spec leaves room

* *Depth n = 8* is read as an expansion-depth cap of 8 plies below the root.
* *Gift* `ĝ(J)` is computed from the opponent's last decision inside Γ̂ using
  conditional values (`[u(J′a′) − u(J′)]⁺`); `--no-gifts` disables it.
* *v\** is our infoset's value under the previous search's final profile.
* Repetition and 50-move draws are not modelled inside the search tree (the referee
  still applies them).
* P is exact until `--belief-cap` (60,000) positions, then subsampled. Raising the cap
  trades search time for accuracy; in the robustness sweep every lost-position recovery
  followed a capped or rebuilt set.

### Options

The server runs `run.sh` with no arguments, so every default below is a competition
setting.

*Clock:* `--budget S` (0 = manage the clock from the header; >0 = flat seconds a move),
`--margin S` (0.06), `--reserve S` (6: clock seconds never spent), `--horizon N` (30:
own moves the base time is spread over), `--inc-use X` (0.90: share of the increment
spent every move).

*Memory:* `--mem-mb N` (3300: a ceiling on the two search trees; the caps below are
scaled down to fit it, so no flag combination can be OOM-killed), `--node-cap N` (3M),
`--belief-cap N` (60000).

*Search:* `--max-depth N` (8), `--min-infoset N` (64; paper 256), `--best-init`,
`--uniform-init` (default), `--warm-start`, `--no-gifts`, `--no-purify`,
`--max-support N` (3), `--puct-c X` (1), `--expand-fraction X` (0.85),
`--setup-fraction X` (0.35: at most this share of the budget evaluates new root
samples), `--eval auto|stockfish|material`, `--stockfish PATH` (default
`bot/stockfish`), `--hash MB` (16), `--seed N`.

*Other:* `--self-check` runs the engine, observation, search and memory checks and
exits; `build.sh` calls it, so a submission cannot ship a binary that fails its first
move.

## 7. Build and environment

* **Cluster:** MIT ORCD Engaging, through `srun --jobid=$JOB --overlap`, not the login
  node. The 2026-11-02 work ran on job 27715197 (node1803, Intel, 8 physical cores);
  the 2026-12-04 reprofile on job 31655924 (node3806, **AMD EPYC 7713**, 32 CPUs = 16
  physical cores {46, 47, 79, 83–86, 93, 95–102} with siblings at +128; 64 GB; 24 h).
  Absolute node counts and timings are therefore not comparable between the two dates;
  the AMD node is the slower per core.
* **Asking srun for cores:** `-c 16` yields 16 *hardware threads*, i.e. 8 physical
  cores; `-c 32 --cpu-bind=none` is needed for all 16 physical cores of this
  allocation. `arena/arena.py` groups whatever CPUs it is given into physical cores and
  refuses a layout that does not fit.
* **Compiler:** g++ 12.2 (the course version) is
  `/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/g++`; the system `g++` is
  8.5, and `module load gcc/12.2.0` does nothing inside `srun bash -c`. Binaries link
  libstdc++ and libgcc statically.
* **Python:** `.venv` with `chess==1.11.2` (the course runtime's version) for the
  referee, arena and tests.
* **`bot/build.sh`** is the script the server runs, so nothing in it may fail or hang:
  it compiles `fow_bot` (`-O2 -march=x86-64-v2 -Wall -Wextra`, override the target with
  `BOT_ARCH`), **retries without `-march`** if the build host rejects that target,
  `strip`s the binary (the workspace is RAM and counts toward the 4 GiB: 9.8 MiB →
  1.0 MiB), and runs `./fow_bot --self-check` so a broken binary fails the build instead
  of the first move. The warnings are deliberately *not* errors: the tree is clean under
  them with g++ 12.2, but a future compiler must not be able to fail the submission.
  Measured: **8.6 s on 2 cores**, against the server's 5-minute limit.
* **Picking a compiler.** The course image guarantees g++ 12.2 with C++20, so `build.sh`
  calls plain `g++` as the course starter does. If that `g++` cannot do C++20 — as on
  this login node, which has 8.5 — it probes `g++-14 … g++-10` and uses the first that
  can, rather than failing. Set `CXX` to override.
* **Stockfish in `build.sh`** is now opt-in (`WITH_STOCKFISH=1`) and off by default, so
  a local build produces exactly what the server's build produces: no `bot/stockfish`,
  and therefore `--eval auto` resolving to the material evaluator. When it is on it runs
  under `timeout ${SF_TIMEOUT:-180}` and a failure is reported but does **not** fail the
  build. Note that Stockfish's own Makefile *downloads* the NNUE net if it is absent, so
  `WITH_STOCKFISH=1` needs network access the course sandbox does not have.
* **`scripts/setup_stockfish.sh`** downloads the net named in `evaluate.h`
  (`nn-1a298aa575a0.nnue`) from tests.stockfishchess.org (GitHub as a fallback), checks
  that its SHA-256 starts with the 12 hex digits in its name, builds both binaries and
  runs a depth-1 sanity search.

```sh
export CXX=/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/g++
bash bot/build.sh                           # what the server builds: fow_bot alone
WITH_STOCKFISH=1 bash bot/build.sh          # also Stockfish 19 (needs network for the net)
```

**Stockfish status (2026-12-04).** Built and working. `WITH_STOCKFISH=1 bash
bot/build.sh` fetched `nn-1a298aa575a0.nnue` (98.5 MB) through Stockfish's Makefile and
produced a 111 MB `bot/stockfish` — Stockfish 19, net embedded, which answers UCI and
evaluates offline once built. It is **not** in the upload, for the size and build-time
reasons in section 11.4, and section 11.4 also has the measured effect of using it as
the leaf evaluator.

## 8. Arena

`arena/arena.py` plays N games between two bots with alternating colours. Every game
is run by the **unmodified course referee** (`referee.run_match`), so rules, clocks
(180 s + 2 s), protocol checks and replay JSON are the server's. The arena adds what
the server's sandbox adds:

* **Turn isolation:** each bot's whole process tree (threads and Stockfish children
  included) is `SIGSTOP`ped after `ready` and after each move, and resumed on its turn,
  through the referee's `turn_control_factory` hook. The freezer signals the process
  group and every process in the tree and waits until all are stopped. Observations are
  buffered meanwhile, exactly as on the server, so no bot thinks on its opponent's time.
  The arena learns each bot's pid by wrapping the referee's `subprocess.Popen`.
* **CPU layout:** bots are started under `taskset`. The referees run on a physical
  core of their own; each concurrent game gets two physical cores (four hardware
  threads) shared by its two bots, as on the server. `--isolate-bots` gives each bot its
  own two cores. All runs so far used referee core 47 (+111) and game slots
  {49, 51}, {53, 55}, {57, 59} (+ siblings), three games at a time.
* **Memory:** a watchdog thread sums RSS over each bot's process tree and kills a bot
  above `--memory-gb` (default 4 GiB); the referee scores that as a loss. Each replay
  records `arenaPeakRSS` (and `arenaOOM` on a kill).

```sh
srun --jobid=$JOB --overlap -N1 -n1 -c 16 .venv/bin/python arena/arena.py \
    --a 'obscuro=bot/run.sh' --b 'baseline=.venv/bin/python referee/baseline.py' \
    --games 40 --parallel 3 --out results/obscuro-vs-baseline
.venv/bin/python arena/arena.py --summarize --out results/obscuro-vs-baseline
```

Options: `--a/--b NAME=COMMAND`, `--games` (20), `--parallel` (1), `--base-time`
(180), `--increment` (2), `--max-plies` (1000), `--memory-gb` (4), `--referee-cores`
(1), `--cores-per-bot` (2), `--isolate-bots`, `--no-freeze`, `--out DIR`,
`--summarize`.

Output in `--out`: `config.json` (commands and CPU layout), `results.jsonl` (one line
per game), `summary.txt` (W/D/L, score, Elo with 95% interval, per-colour split,
termination reasons, plies) and `games/*.json` (official replay format, including each
bot's last 16 KiB of stderr). Re-running with the same `--out` resumes unfinished
matches. The allocation's 8 physical cores fit one referee core plus three games.

## 9. The opponent: hacosi/fowchess

Cloned to `~/projects/fow-external/fowchess`. Its README describes it as a
course-protocol bot adapted from Misty (github.com/brianhliou/misty), an open-source
implementation based on the Obscuro paper. Its search is Python; its position evaluator
is a bundled Stockfish 11, which its own `build.sh` built in about 12 s. Options include
`--max-time` (default 2.0 s), `--particles` (256), `--roots` (8), `--solver`,
`--move-selection` and `--search`.

It reads the clock header too, and budgets
`min(--max-time, remaining / 30 + 0.7 * increment, remaining / 2)` a move. With its
default `--max-time 2.0` that cap binds throughout a 180+3 game, so **its default is
2 s a move** while ours is about 8 s falling to 3 s: the asymmetry is each bot's own
time management, not a handicap. `--max-time 8.0` makes its formula give ~8 s early and
decay like ours, which is the equal-time arm of the reprofile.

`bash scripts/profile_matches.sh [GAMES] [PARALLEL] [ABC]` builds it if needed and
plays the three runs of section 11. `bash scripts/vs_fowchess.sh` is the older
fixed-1-s-each script that produced `results/vs-fowchess-material`.

## 10. Verification

```sh
G=build/fow_selftest
$CXX -std=c++20 -O2 -pthread -o $G bot/src/selftest.cpp bot/src/{chess,belief,eval,solver,priors}.cpp
(cd tests && ../.venv/bin/python gen_vectors.py --games 300 --out ../build/vectors.txt)
$G vectors build/vectors.txt   # moves, observations, make-move vs python-chess
$G belief 30 7 60              # 30 games, seed 7, up to 60 plies
$G cfr                         # PCFR+ on small matrix games with known equilibria
bash scripts/robustness.sh     # arena games vs baseline, uniform random, self-play
```

| Test | Checks | Result |
| --- | --- | --- |
| `vectors` | move generation, both observations and the state after each move, against the python-chess reference, over 300 random games | 48,502 positions and 1,569,927 moves (incl. 243 castling and 414 promotion moves), 0 mismatches |
| `belief` | both players' P contain the true position after every ply of random games (a game stops once P passes 300k) | 1,289 plies, 0 misses, largest P 1.93M, about 0.3 µs per position update |
| `cfr` | last iterate on matching pennies and on [[1, −1], [−1, 0]] | (½, ½) value 0; (⅓, ⅓) value −⅓ |
| `robustness.sh` | 24 full arena games | no illegal or fallback move; slowest move 0.941 s; peak RSS 818 MB |
| `fow_bot --self-check` | the binary starts, generates 20 moves from the start position, produces White's known first observation, round-trips `e2e4`, and completes a 0.3 s search | run by `build.sh` on every build, server included |
| `scripts/validate_submission.py` | the upload's shape, a 2-core build inside 5 minutes, and a game against `baseline.py` in each colour | all checks PASS (section 12) |
| clock simulation (500 of our own moves) | the budget rule cannot reach 0 at 180+2 or 180+3, even with a 1 s-per-move systematic overrun | settles at 12–17 s; see section 6 |

## 11. Results

### 11.1 Every match so far

Our bot on the **material stand-in evaluator** throughout, each bot frozen on its
opponent's turn, two physical cores shared by the two bots of a game, 4 GiB each.

| Run (`results/…`) | Opponent | Clock | Games | Score | Elo (95%) |
| --- | --- | --- | --- | --- | --- |
| `smoke-baseline` | course `baseline.py` | 180+2, 1 s/move | 2 | +2 =0 −0 | – |
| `robust-baseline` | course `baseline.py` | 180+2, 1 s/move | 12 | +12 =0 −0 | – |
| `robust-uniform` | course `uniform_random.py` | 180+2, 1 s/move | 6 | +6 =0 −0 | – |
| `robust-selfplay` | itself | 180+2, 1 s/move | 6 | +3 =2 −1 | +120 [−94, +576] |
| `vs-fowchess-material` | `hacosi/fowchess` | 180+2, 1 s/move | 20 | +16 =1 −3 (82.5%) | +269 [+120, +717] |
| `profile-A-defaults-180p3` | `hacosi/fowchess` | **180+3, clock-managed** | 24 | **+23 =0 −1 (95.8%)** | **+545 [+343, +2400]** |
| `profile-B-equal8s-180p3` | `hacosi/fowchess`, `--max-time 8` | **180+3, clock-managed** | 24 | **+22 =0 −2 (91.7%)** | **+417 [+248, +2400]** |
| `profile-C-defaults-180p2` | `hacosi/fowchess` | **180+2, clock-managed** | 24 | **+24 =0 −0 (100%)** | **+2400 [+2400, +2400]** |
| `validate-submission` | course `baseline.py`, **from the ZIP** | 180+2 | 2 | +2 =0 −0 | – |

The three `profile-*` runs are the reprofile: the bot now manages its own clock from
the protocol header instead of playing a flat 1 s, which is what lifted it from 82.5%
to 95.8% against the same opponent on the same hardware. Every loss in all three runs
was a captured king, never a timeout, a crash or an illegal move. Colour split: 11/12
and 12/12 (A), 10/12 and 12/12 (B), 12/12 and 12/12 (C).

### 11.2 Move by move, at the server's limits

Medians over every move of all 24 games in each run; our budget line is the one that
matters for conformance, since the course forfeits a bot whose clock reaches 0.

| | A: 180+3 defaults | B: 180+3, both ~8 s | C: 180+2 defaults |
| --- | --- | --- | --- |
| Our moves | 686 in 24 games | 943 in 24 games | 691 in 24 games |
| Time per move | 6.24 s (mean 6.27, **max 8.34**) | 5.66 s (mean 5.87, **max 8.35**) | 5.40 s (mean 5.40, **max 7.44**) |
| **Moves over our own budget** | **0** (worst margin −0.065 s) | **0** (−0.077 s) | **0** (−0.071 s) |
| Lowest clock we ever reached | **35.6 s** (ply 131) | **40.2 s** (ply 117) | **48.6 s** (ply 93) |
| Tree | 2.11M nodes (cap hit on 32%) | 2.47M (36%) | 1.78M (23%) |
| CFR iterations | 760 | 486 | 692 |
| Leaf expansions | 52,333 (5,546 failed steps) | 61,933 (7,548) | 44,878 (5,172) |
| Belief \|P\| | 177 (subsampled on 254/686) | 382 (405/943) | 106 (70/691) |
| Regime | Resolve 542, Maxmargin 144 | Resolve 758, Maxmargin 185 | Resolve 512, Maxmargin 179 |
| **Peak RSS** | **937 MiB** (median 838) | **982 MiB** (median 863) | **901 MiB** (median 833) |
| Fallback moves | 0 | 0 | 0 |

And the opponent, for scale:

| | A | B | C |
| --- | --- | --- | --- |
| Their moves | 703 | 953 | 703 |
| Time per move | 1.97 s (max 2.02) | 5.42 s (max 7.77) | 1.96 s (max 2.02) |
| Their lowest clock | 180.0 s | 53.0 s | 180.0 s |
| Tree | 442 nodes (max 2,975) | 773 (max 5,628) | 431 (max 2,930) |
| CFR iterations | 5 | 12 | 5 |
| Search ran out of time | 290 of 703 moves | 146 of 953 | 262 of 703 |
| Peak RSS | 102 MiB | 110 MiB | 91 MiB |

fowchess defaults to about 2 s a move whatever the increment, so at +2 it roughly
breaks even and its clock never falls below the 180 s it started with. Run B gives it
our time instead: 8 s a move quadruples its search, which buys it 4.1 points of score
(95.8% → 91.7%) and 21 more plies a game, but it still only reaches a few hundred
nodes against our 2.5M. **The edge is search volume, not evaluation** — a compiled
solver against a Python one.

### 11.3 Why the clock and the memory are safe

Three independent checks, because a timeout or an OOM kill is an immediate loss:

* **Arithmetic.** A 500-move simulation of `budget_for` from 180+3 never reaches 0;
  the clock settles at a fixed point of `6 + 3·increment` (16.8 s at +3, 13.8 s at
  +2). Injecting a hypothetical move that overruns by 1 s still does not forfeit,
  because of the quarter-of-remaining floor (section 6).
* **Agreement with the referee.** Over 42 moves the referee charged us a median
  0.1 ms and at worst 0.6 ms more than the bot measured for itself, so the bot's own
  accounting is the referee's. Across all 2,320 moves of the three runs, the minimum
  clock computed from our stderr equals the minimum in the referee's replay frames
  exactly (35.61 / 40.20 / 48.62 s).
* **Observation.** 72 games, 2,320 of our moves, **zero** moves over budget and zero
  forfeits; the worst case in any game left 35.6 s on the clock. A 2 s sudden-death
  stress run (no increment, no base) also never forfeited, moving in about 20 ms.

Memory: the worst peak in any game was **982 MiB against the 4 GiB limit**, and
`--mem-mb` (default 3300) scales the three pools before allocation, so no combination
of flags can be OOM-killed. `clamp_memory` is also retried on `std::bad_alloc` with a
halved ceiling, in case the sandbox refuses a reservation this hardware allows.

### 11.4 Stockfish leaves versus the material stand-in

Stockfish 19 now builds offline from the vendored source — the 98.5 MB NNUE net was
already in the tree, so nothing is downloaded — and the resulting binary evaluates
positions correctly. Its cost is one `go depth 1` MultiPV round-trip **per expansion**,
so it reshapes the search rather than simply improving it. One move from the start
position, 7.4 s budget, same binary, same budget:

| | material-qsearch | stockfish-d1-multipv |
| --- | --- | --- |
| Leaf expansions | 112,890 | 9,759 (**11.6× fewer**) |
| Tree | 3.00M nodes (cap) | 266k nodes |
| CFR iterations | 1,481 | 52,514 (**35× more**) |
| Failed GT-CFR steps | 28,204 | 133 |

So it is a real trade — a far smaller tree with far better leaf values and many more
CFR passes over it — not a straight loss, and it cannot be settled by reasoning about
round-trip cost alone. **`results/ab-stockfish-180p2`, 24 games head to head at 180+2:**

| | obscuro-sf | obscuro-mat |
| --- | --- | --- |
| Score | **+13 =4 −7 (62.5%)** | +7 =4 −13 (37.5%) |
| Elo | **+89 [−35, +242]** (95%) | — |
| Tree | 95,954 nodes (cap never hit) | 1,129,258 (cap hit on 9%) |
| CFR iterations | **14,659** | 582 |
| Leaf expansions | 2,395 (51 failed steps) | 28,295 (4,659) |
| Peak RSS | **503 MiB** | 1,000 MiB |
| Time per move | 4.08 s (max 7.45) | 4.07 s (max 7.45) |

Stockfish leaves are **probably worth about 90 Elo, but the interval includes zero**:
24 games cannot separate them, and 62.5% is what a coin would produce about 12% of the
time. They are also *cheaper* in memory — half the RSS, because the tree is 12× smaller
— which is the opposite of what one would guess. The honest summary is that this is a
promising but unproven configuration that cannot be uploaded anyway, so resolving its
significance would not change the submission.

These were also the longest games measured anywhere in this project (mean 106.7 plies,
max 198, four threefold draws), which makes them the best clock evidence in the README:
over 2,314 moves **no move went over budget**, and the lowest clock either side reached
was 19.7 s at ply 197.

Stockfish is **not** in the upload either way: the binary embeds a 98.5 MB net, which
would take the archive from 30 KiB to about 105 MiB against a 128 MiB limit, and
building it on the server would spend most of the 5-minute build allowance. `build.sh`
therefore only builds it when `WITH_STOCKFISH=1`, so a default local build produces
exactly what the server produces, and `--eval auto` resolves to the material evaluator
in the submitted archive.

## 12. Submission archive and local validation

```sh
.venv/bin/python scripts/package.py                 # -> dist/fow-obscuro.zip
.venv/bin/python scripts/validate_submission.py     # the server's own validation steps
```

`scripts/package.py` writes the upload: `run.sh` and `build.sh` at the archive root and
`src/*.{h,cpp}` beside them — **11 entries, 30 KiB compressed, 100 KiB expanded**, with
no symlinks, no hidden files (including NFS `.nfs*` leftovers of a replaced binary), no
built artefacts and no `selftest.cpp`. `bot/third_party/stockfish` is deliberately left
out: the server has no network for the NNUE net, the binary embeds 98.5 MB of net (which
would take the archive to about 105 MiB of the 128 MiB limit), and most of the 5-minute
build allowance would go on building it — for a gain of 62.5% over 24 games whose 95%
interval still includes zero (sections 11.4, 14). `--with-stockfish` packs it anyway and
refuses to do so without a bundled `.nnue`.

`scripts/validate_submission.py` then repeats what the Submit page says validation
does, locally and against the official referee:

| Check | Result (2026-12-04) |
| --- | --- |
| `run.sh` and `build.sh` at the archive root | PASS |
| no symlinks, no absolute or `..` paths | PASS |
| entries ≤ 10,000 / ≤ 128 MiB / ≤ 512 MiB expanded | PASS (11 / 0.03 MiB / 0.10 MiB) |
| `build.sh` succeeds on 2 physical cores | PASS (`--self-check` plays d2d4 after 225,379 nodes) |
| build inside the 5-minute limit | PASS (10.2 s) |
| one game against `baseline.py` in each colour, 180+2 | PASS (+2 =0 −0, 42 and 17 plies) |
| no protocol, clock or memory failure | PASS |
| peak RSS under 4 GiB | PASS (0.80 GiB) |

Re-run after the final hardening (the `bad_alloc` retry, the compiler probe, `-Wall
-Wextra`, Stockfish made opt-in): **all 13 checks pass**, and the three engine
self-tests still pass on the patched tree — CFR reaches both known equilibria,
1,569,927 generated moves match python-chess with 0 failures, and 1,098 plies of belief
tracking lose the true position 0 times.

The games in that run exposed one real packaging trap. The archive does store the
scripts' mode bits and `unzip` restores them, but Python's `zipfile.extractall` — which
the validator uses, and which a server may well use too — does not, so `run.sh`
unpacked that way cannot be exec'd. The course README says the server invokes both
scripts with Bash and that they need no executable bit, so the validator now does the
same (`bash .../run.sh`). Before that fix both validation games ended with "Bot exited
before completing startup", which is exactly how this would have shown up on the
server.

## 13. Bugs found and fixed

* **Quiescence-search sort** (`eval.cpp`): the comparator called `std::find` on the
  array being sorted (undefined behaviour); now sorts (score, index) pairs.
* **Retained-tree copy** (`solver.cpp`, `build_from_old`): children were pushed before
  their infoset was created, so a failed infoset allocation left dangling entries; the
  infoset is now created first.
* **PUCT root visit counter**: a `static thread_local` counter was never reset between
  moves; now a member (`root_visits_`) reset each turn.
* **Visibility leftover** (`chess.cpp`): `return vis & ~(own & ~own)` (a no-op) became
  `return vis`.
* An unused variable in `Belief::after_opp_move` was removed.
* **Belief test runtime:** the uncapped test timed out in random play, where P grows
  without bound; the test now stops a game once P passes 300k and takes a ply limit.

Tooling problems worked around: the PDF reader needed poppler (`pdftoppm`), so the
paper's text was extracted with `pypdf`; the rules page is rendered by JavaScript, so
the rules were read from its JS bundles; `module load gcc/12.2.0` is a no-op under
`srun bash -c`, so the compiler is called by full path.

## 14. Limitations and open questions

* **Stockfish is measured but unresolved, and unshippable.** It builds, runs offline
  and scores 62.5% over 24 games head to head, but the 95% interval is [−35, +242] Elo,
  so it is not proven stronger. It cannot go in the upload regardless: the 98.5 MB net
  would take the archive to ~105 MiB of a 128 MiB limit, and fetching that net needs
  network the sandbox does not have (sections 7, 11.4). A small net (~10 MB) or a
  distilled evaluator of our own is the way to get these leaf values into the upload.
* **Everything submitted therefore uses the material evaluator**, as every match in
  section 11.1 does.
* **Approximate beliefs.** P was subsampled on 254 of 686 moves in run A and 405 of 943
  in run B — and on 834 of 1,152 moves in the much longer games of the Stockfish A/B,
  where the median \|P\| reached 7,104. In the robustness sweep the true position was
  lost 8 times, always after a subsampled or rebuilt set, so this is the likeliest
  remaining source of blunders.
* **Few CFR iterations on big trees** (median about 1,000 per move): the last iterate
  may be far from equilibrium, and no Nash-gap measurement is implemented.
* **Spec-driven departures from the paper** with unmeasured cost: uniform start
  instead of best-child, retained infosets restarting uniform, and the hard 8-ply cap.
* `--min-infoset` is 64 against the paper's 256.
* Repetition and 50-move draws are not modelled in the search tree.
* **The node cap binds at the real clock.** At about 6 s a move the tree reaches
  `--node-cap` 3M on 23–36% of our moves, so part of the extra time goes into CFR
  iterations on a saturated depth-8 tree rather than a wider one. 10M nodes fit in
  memory (measured 1.6–2.4 GiB mid-game against 0.8–1.0 GiB at 3M), but the one A/B
  attempt was **inconclusive** — 3 self-play games, all threefold draws — and a bigger
  tree buys fewer CFR iterations, which section 14 already lists as the scarce
  resource. 3M is kept as the default; `--node-cap` and `--mem-mb` expose the trade.
* **Elo intervals are still wide**: 24 games a run.
* **Server unknowns that remain:** whether the upload works on the real server (it has
  never been uploaded — only validated locally, section 12), and whether the server CPU
  accepts `-march=x86-64-v2` (`build.sh` now retries without it rather than failing).
  Stockfish's own build limit no longer matters: it is not in the upload.

## 15. Next steps

1. Upload `dist/fow-obscuro.zip` on the Submit page and read the server's own build and
   test logs; everything up to that point is verified locally (section 12).
2. Get better leaf values into the upload. Stockfish itself cannot go in (98.5 MB net,
   no network), but it is worth about 90 Elo at 62.5% over 24 games — unproven, since
   the interval includes zero (section 11.4). The shippable version is a small net:
   Stockfish's own ~10 MB small net, or a net distilled onto the positions this search
   actually reaches, loaded in-process instead of over UCI.
3. More games: 100+ a run would narrow the Elo intervals of section 11 from roughly
   ±200 to ±100.
4. Settle the node-cap question with a real A/B. Head-to-head between *different*
   configurations works — the Stockfish A/B produced 20 decisive games in 24 — so the
   3M-vs-10M question can be answered the same way; it was only *identical* self-play
   that drew every game.
5. Tune `--belief-cap`, `--min-infoset` (paper: 256), `--warm-start`, `--best-init`,
   and the clock parameters `--horizon` / `--inc-use`.

## 16. Development log

1. Confirmed access to the allocation (job 27715197 on node1803: 8 physical cores,
   64 GB, 10 h).
2. Read the rules (site JS bundles and starter kit) and the paper; summarised its
   method and claims (section 5).
3. Set aside the older `~/projects/fog-of-war` repository and started this project in
   C++20, with Python only for the referee, arena, tests and packaging.
4. Wrote the rules engine and verified it against python-chess on 1.57M moves.
5. Wrote the belief tracker and verified it never loses the true position in random
   play.
6. Wrote the solver (KLUSS subgame, gadget, PCFR+, one-sided GT-CFR, purification) and
   its CFR self-test.
7. Wrote the arena around the official referee; ran a smoke test and the robustness
   sweep (26 games including the smoke test, no failures).
8. Cloned `hacosi/fowchess`, built its Stockfish 11, and played the 20-game match
   (+16 =1 −3).
9. Tried twice to build Stockfish 19; both attempts were blocked by Claude Code's
   permission check, so all games so far use the material stand-in.

### 2026-12-04: reprofile at the real clock, and a submittable archive

1. Read the new starter kit (`starter.zip`, 2026-12-04) and the Submit page. The
   referee, `baseline.py` and `uniform_random.py` are **byte-identical** (md5) to the
   copies in `referee/`, so section 3's rules and the engine's verification still hold;
   the kit adds `starters/{python,cpp,rust,neural}` templates and `requirements.txt`.
   The Submit page states the sandbox limits in section 2 and a **180+2** clock.
2. Gave the bot clock management: it parses `base` and `increment` from the header and
   spends `0.90 * increment + (clock − 6) / 30` a move under three floors, instead of a
   flat 1 s (section 6). Verified by simulation over 500 moves and in every game since.
3. Bounded memory structurally (`--mem-mb`, default 3300), so no combination of flags
   can be OOM-killed, and measured what a game actually uses.
4. Made `build.sh` server-proof (no-network, 5-minute, 2-core, `-march` fallback,
   `strip`, `--self-check`) and `package.py` produce a conformant 30 KiB archive;
   added `scripts/validate_submission.py` (section 12) and
   `scripts/profile_report.py` (the per-move profile in section 11).
5. Reprofiled against `hacosi/fowchess` at 180+3 and 180+2, 24 games a run, and
   stress-tested the clock in 2 s sudden death (section 11).
6. Built Stockfish 19 (it works offline; the vendored net made the download the
   Makefile does unnecessary on a second build) and measured `--eval stockfish`: 11.6×
   fewer expansions for 35× more CFR iterations, then 62.5% over 24 games head to head
   with a 95% interval that includes zero (section 11.4). Kept it **out** of the upload
   and made it opt-in (`WITH_STOCKFISH=1`) so a local build matches the server's.
7. Hardened three details found while finishing: the pool allocation is retried on
   `std::bad_alloc` with a halved ceiling; `build.sh` probes for a C++20 compiler
   instead of failing on an old default `g++`; and `-Wall -Wextra` are on (the tree is
   clean under them) but deliberately not errors.
8. Fixed `profile_report.py`, which printed the opponent's clock as a hard-coded
   `0.0 s` because fowchess logs none. It now reads the referee's replay frames, which
   are authoritative for both bots, and that confirmed our own clock accounting agrees
   with the referee's to the exact second at the minimum of all three runs.

Licences: `referee/` is the course starter kit with its licence files
(`GPL-2.0.txt`, `credits.txt`); `bot/third_party/stockfish/` is Stockfish with its own
licence (`Copying.txt`) and `AUTHORS`.
# fow-obscuro
