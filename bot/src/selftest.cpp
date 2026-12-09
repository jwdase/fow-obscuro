// Engine self-tests.
//   fow_selftest vectors FILE      compare with python-chess vectors (tests/gen_vectors.py)
//   fow_selftest belief GAMES SEED belief sets always contain the true position
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cmath>
#include <cstring>

#include "belief.h"
#include "chess.h"
#include "solver.h"
#include "priors.h"

using namespace fow;

static bool build_position(const std::string& board, const std::string& turn, int castling, int ep,
                           int halfmove, Position& p) {
  p.clear();
  if (board.size() != 64) return false;
  for (int sq = 0; sq < 64; ++sq) {
    char ch = board[sq];
    if (ch == '-') continue;
    static const char* L = "pnbrqk";
    int pt = -1, c = -1;
    for (int i = 0; i < 6; ++i) {
      if (ch == L[i]) pt = i, c = BLACK;
      if (ch == L[i] - 32) pt = i, c = WHITE;
    }
    if (pt < 0) return false;
    p.put(sq, c, pt);
  }
  p.side = turn == "w" ? WHITE : BLACK;
  p.castling = uint8_t(castling);
  p.ep = ep < 0 ? NO_SQ : uint8_t(ep);
  p.halfmove = uint8_t(halfmove);
  return true;
}

static int test_vectors(const char* path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path);
    return 2;
  }
  std::string line;
  long lines = 0, failures = 0, moves_checked = 0;
  while (std::getline(in, line)) {
    ++lines;
    std::istringstream ss(line);
    std::string board, turn, obsw, obsb, played;
    int castling, ep, halfmove, status, n;
    ss >> board >> turn >> castling >> ep >> halfmove >> obsw >> obsb >> status >> n;
    std::vector<std::string> expect(n);
    for (auto& m : expect) ss >> m;
    ss >> played;
    Position p;
    if (!build_position(board, turn, castling, ep, halfmove, p)) {
      std::fprintf(stderr, "line %ld: bad position\n", lines);
      return 2;
    }
    auto fail = [&](const std::string& what) {
      if (failures < 20) std::fprintf(stderr, "line %ld: %s\n  fen %s\n", lines, what.c_str(), to_fen(p).c_str());
      ++failures;
    };
    MoveList ml;
    gen_moves(p, ml);
    std::vector<std::string> got;
    for (int i = 0; i < ml.n; ++i) got.push_back(move_uci(ml.m[i]));
    std::sort(got.begin(), got.end());
    moves_checked += n;
    if (got != expect) {
      std::string g, e;
      for (auto& x : got) g += x + " ";
      for (auto& x : expect) e += x + " ";
      fail("moves differ\n  got    " + g + "\n  expect " + e);
    }
    std::string ow = obs_string(make_obs(p, WHITE)), ob = obs_string(make_obs(p, BLACK));
    if (ow != obsw) fail("white obs differs\n  got    " + ow + "\n  expect " + obsw);
    if (ob != obsb) fail("black obs differs\n  got    " + ob + "\n  expect " + obsb);
    Obs po;
    if (!parse_obs(obsw, po) || obs_string(po) != obsw) fail("obs parse roundtrip");
    if (!consistent(p, WHITE, po)) fail("consistent() rejects the true position (white)");
    if (parse_obs(obsb, po) && !consistent(p, BLACK, po)) fail("consistent() rejects the true position (black)");
    if ((status == 2) != (ml.n == 0)) fail("no-legal-move status differs");
    if (played == "-") continue;
    std::string nb, nt;
    int nc, ne, nh, ncap;
    ss >> nb >> nt >> nc >> ne >> nh >> ncap;
    Move m = parse_uci(played);
    if (!ml.contains(m)) {
      fail("played move not generated: " + played);
      continue;
    }
    Position q = p;
    make_move(q, m);
    Position expect_q;
    build_position(nb, nt, nc, ne, nh, expect_q);
    if (board_string(q) != nb) fail("board after " + played + " differs: " + board_string(q) + " vs " + nb);
    if (q.side != expect_q.side) fail("side after move differs");
    if (q.castling != expect_q.castling)
      fail("castling after " + played + " differs: " + std::to_string(q.castling) + " vs " + std::to_string(nc));
    if (q.ep != expect_q.ep) fail("ep after " + played + " differs");
    if (q.halfmove != expect_q.halfmove) fail("halfmove after " + played + " differs");
    if (int(mover_king_capturable(q)) != ncap) fail("king-capturable after " + played + " differs");
  }
  std::printf("vectors: %ld positions, %ld moves checked, %ld failures\n", lines, moves_checked, failures);
  return failures ? 1 : 0;
}

static int test_belief(int games, uint64_t seed, int max_plies) {
  Rng rng(seed);
  long plies = 0, misses = 0, exploded = 0;
  size_t max_p = 0;
  double total_p = 0, total_s = 0;
  for (int g = 0; g < games; ++g) {
    Position truth;
    truth.set_start();
    Belief bel[2];
    bel[WHITE].cap = bel[BLACK].cap = 1u << 30;  // exact: never subsample in this test
    bel[WHITE].reset(WHITE);
    bel[BLACK].reset(BLACK);
    for (int ply = 0; ply < max_plies; ++ply) {
      if (bel[WHITE].P.size() > 300000 || bel[BLACK].P.size() > 300000) {
        ++exploded;  // random play gives sets far larger than real games; stop this game
        break;
      }
      MoveList ml;
      gen_moves(truth, ml);
      if (!ml.n) break;
      // mostly safe random moves
      std::vector<Move> safe;
      for (int i = 0; i < ml.n; ++i) {
        Position t = truth;
        make_move(t, ml.m[i]);
        if (!mover_king_capturable(t)) safe.push_back(ml.m[i]);
      }
      if (safe.empty()) break;
      Move m = safe[rng.below(safe.size())];
      const int mover = truth.side;
      make_move(truth, m);
      MoveList reply;
      gen_moves(truth, reply);
      if (!reply.n) break;
      Obs om = make_obs(truth, mover), oo = make_obs(truth, mover ^ 1);
      BeliefStats a = bel[mover].after_own_move(m, om, rng);
      BeliefStats b = bel[mover ^ 1].after_opp_move(oo, rng);
      total_s += a.seconds + b.seconds;
      ++plies;
      const uint64_t th = pos_hash(truth);
      for (int c = 0; c < 2; ++c) {
        bool found = false;
        for (const Position& s : bel[c].P)
          if (pos_hash(s) == th && s.same_state(truth)) found = true;
        if (!found) {
          ++misses;
          if (misses < 10)
            std::fprintf(stderr, "game %d ply %d: colour %d lost the truth (|P|=%zu) fen %s\n", g, ply, c,
                         bel[c].P.size(), to_fen(truth).c_str());
          bel[c].P.assign(1, truth);  // resynchronise and continue
        }
        max_p = std::max(max_p, bel[c].P.size());
        total_p += double(bel[c].P.size());
      }
    }
  }
  std::printf(
      "belief: %d games, %ld plies, misses %ld, stopped-large %ld, max |P| %zu, mean |P| %.1f, "
      "%.1f us/update, %.3f us per position-update\n",
      games, plies, misses, exploded, max_p, total_p / std::max(1L, 2 * plies),
      1e6 * total_s / std::max(1L, 2 * plies), 1e6 * total_s / std::max(1.0, total_p));
  return misses ? 1 : 0;
}

namespace fow {

// Two-player matrix games written as trees: we (WHITE) pick a row at the root, the
// opponent picks a column without seeing it (both opponent nodes share an infoset).
// Runs the live cfr_iteration/update code and checks the known equilibria.
int solver_selftest() {
  struct Game {
    const char* name;
    float pay[2][2];  // our payoff
    float row, col, value;  // equilibrium P(first row), P(first column), value
  };
  const Game games[] = {{"matching pennies", {{1, -1}, {-1, 1}}, 0.5f, 0.5f, 0.0f},
                        {"biased matching", {{1, -1}, {-1, 0}}, 1.0f / 3, 1.0f / 3, -1.0f / 3}};
  int failures = 0;
  for (const Game& g : games) {
    SolverConfig cfg;
    cfg.node_cap = 64;
    cfg.infoset_cap = 8;
    cfg.action_cap = 32;
    MaterialEvaluator me;
    Solver s(cfg, &me);
    Tree& T = s.trees_[0];
    T.clear();
    T.us = WHITE;
    auto blank = [&](uint32_t i, int side, int depth, uint32_t parent, uint16_t action) {
      Node& n = T.nodes[i];
      std::memset(&n, 0, sizeof(n));
      n.pos.clear();
      n.pos.side = uint8_t(side);
      n.depth = uint8_t(depth);
      n.parent = parent;
      n.action = action;
      n.child = n.infoset = NONE;
    };
    const uint32_t root = T.new_block(1), rows = T.new_block(2), leaves = T.new_block(4);
    blank(root, WHITE, 0, NONE, 0);
    const Move mv[2] = {mk_move(8, 16), mk_move(9, 17)};
    const float q0[2] = {0, 0};
    for (uint32_t r = 0; r < 2; ++r) {
      blank(rows + r, BLACK, 1, root, uint16_t(r));
      for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t leaf = leaves + 2 * r + c;
        blank(leaf, WHITE, 2, rows + r, uint16_t(c));
        T.nodes[leaf].value = g.pay[r][c];
        T.nodes[leaf].flags = F_TERMINAL;
      }
      T.nodes[rows + r].child = leaves + 2 * r;
      T.nodes[rows + r].nchild = 2;
      // same opponent key for both rows: one opponent infoset
      T.nodes[rows + r].infoset = T.find_or_create_infoset(0xB1ACCULL, BLACK, 1, 2, mv, q0, true, -1, 0, nullptr);
      T.nodes[rows + r].flags = F_EXPANDED;
    }
    T.nodes[root].child = rows;
    T.nodes[root].nchild = 2;
    T.nodes[root].infoset = T.find_or_create_infoset(0x5EEDULL, WHITE, 0, 2, mv, q0, true, -1, 0, nullptr);
    T.nodes[root].flags = F_EXPANDED;
    T.roots.emplace_back();
    RootJ& J = T.roots.back();
    J.nodes = {root};
    J.chance = {1.0f};
    J.v_alt = 1.0f;  // exiting is worthless to the opponent: plain equilibrium play
    J.alpha = 1.0f;
    J.mm = 1.0f;
    J.pi = 1.0f;
    const Infoset& Iw = T.infosets[T.nodes[root].infoset];
    const Infoset& Ib = T.infosets[T.nodes[rows].infoset];
    double avg_row = 0, avg_col = 0;
    const int iters = 20000;
    for (int t = 0; t < iters; ++t) {
      s.cfr_iteration(T);
      avg_row += T.acts[Iw.offset].strat;
      avg_col += T.acts[Ib.offset].strat;
    }
    avg_row /= iters;
    avg_col /= iters;
    const float last_row = T.acts[Iw.offset].strat, last_col = T.acts[Ib.offset].strat;
    float value = 0;
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 2; ++c)
        value += (r ? 1 - last_row : last_row) * (c ? 1 - last_col : last_col) * g.pay[r][c];
    const bool ok = std::fabs(last_row - g.row) < 0.02f && std::fabs(last_col - g.col) < 0.02f &&
                    std::fabs(value - g.value) < 0.02f;
    std::printf("cfr %-17s last iterate row %.4f col %.4f value %+.4f | average row %.4f col %.4f | "
                "expected %.4f %.4f %+.4f %s\n",
                g.name, last_row, last_col, value, avg_row, avg_col, g.row, g.col, g.value,
                ok ? "OK" : "FAIL");
    failures += !ok;
    // Priors change exploration only at our current root infoset. They do not
    // replace regrets/strategies or leak our policy into other infosets/players.
    TurnPriors priors;
    priors.action_factors[mv[0]] = 0.1f;
    priors.action_factors[mv[1]] = 1.9f;
    s.turn_priors_ = &priors;
    auto& I = T.infosets[T.nodes[root].infoset];
    T.our_key = I.key;
    const uint64_t root_key = I.key;
    bool prior_ok = true;
    for (int context = 0; context < 3; ++context) {
      I.visits = 0; I.key = context == 1 ? root_key + 1 : root_key;
      I.player = context == 2 ? BLACK : WHITE;
      for (int a = 0; a < 2; ++a) {
        auto& action = T.acts[I.offset + a];
        action.q = action.mean = 0; action.m2 = 2; action.samples = 2;
        action.n = 0; action.strat = 0.5f;
      }
      Rng rng(17); int second = 0;
      for (int i = 0; i < 6000; ++i) second += s.explore_action(T, I, rng) == 1;
      prior_ok &= context == 0 ? second > 3600 : std::abs(second - 3000) < 300;
    }
    s.turn_priors_ = nullptr;
    std::printf("root action-prior isolation %s\n", prior_ok ? "OK" : "FAIL");
    failures += !prior_ok;
  }
  return failures;
}

}  // namespace fow

int main(int argc, char** argv) {
  init_tables();
  if (argc >= 2 && std::string(argv[1]) == "cfr") return fow::solver_selftest() ? 1 : 0;
  if (argc >= 3 && std::string(argv[1]) == "vectors") return test_vectors(argv[2]);
  if (argc >= 2 && std::string(argv[1]) == "belief") {
    int games = argc >= 3 ? std::atoi(argv[2]) : 20;
    uint64_t seed = argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : 1;
    int max_plies = argc >= 5 ? std::atoi(argv[4]) : 80;
    return test_belief(games, seed, max_plies);
  }
  std::fprintf(stderr, "usage: %s cfr | vectors FILE | belief GAMES SEED [MAX_PLIES]\n", argv[0]);
  return 2;
}
