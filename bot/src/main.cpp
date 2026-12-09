// fow_bot: course stdin/stdout protocol around the subgame solver.
//
//   <- fow
//   <- w 180 2          colour, base seconds, increment seconds
//   -> ready            (within 15 s; initialisation is off the clock)
//   <- 64-char observation before every ply (both players)
//   <- remaining clock  (only the mover)
//   -> move e2e4
//
// Observations are queued and processed when the clock prompt arrives, so belief
// updates are charged to our own move exactly as on the server (where the bot is
// paused between turns and receives buffered observations on resume).
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "belief.h"
#include "chess.h"
#include "eval.h"
#include "solver.h"
#include "priors.h"

using namespace fow;

namespace {

const char* kVersion = "fow-obscuro 0.1 (KLUSS + PCFR+ + one-sided GT-CFR)";

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Options {
  // budget == 0: derive the per-move budget from the clock (budget_for below).
  // budget  > 0: flat seconds per move, as in the 1 s experiments.
  double budget = 0;
  double margin = 0.06;    // kept back for I/O and scheduling jitter
  double reserve = 6.0;    // clock seconds never spent
  double horizon = 30.0;   // own moves the base time is spread over
  double inc_use = 0.90;   // share of the increment spent on every move
  size_t mem_mb = 3300;    // hard ceiling on the two search trees (server kills at 4 GiB)
  bool self_check = false; // verify the binary runs, then exit (used by build.sh)
  std::string eval = "auto";  // auto | stockfish | material
  std::string stockfish;      // default: ./stockfish next to the binary
  int hash_mb = 16;
  uint64_t seed = 0;
  size_t belief_cap = 60000;
  std::string belief_model, action_model;
  float belief_mix = 0.25f, action_mix = 0.1f;
  float belief_temperature = 1.0f, action_temperature = 2.0f;
  size_t prior_pool = 1024;
  double prior_budget_fraction = 0.1;
  SolverConfig solver;
};

bool parse_args(int argc, char** argv, Options& o) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&](void) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--budget") o.budget = std::atof(val());
    else if (a == "--margin") o.margin = std::atof(val());
    else if (a == "--reserve") o.reserve = std::atof(val());
    else if (a == "--horizon") o.horizon = std::atof(val());
    else if (a == "--inc-use") o.inc_use = std::atof(val());
    else if (a == "--mem-mb") o.mem_mb = std::strtoull(val(), nullptr, 10);
    else if (a == "--eval") o.eval = val();
    else if (a == "--stockfish") o.stockfish = val();
    else if (a == "--hash") o.hash_mb = std::atoi(val());
    else if (a == "--seed") o.seed = std::strtoull(val(), nullptr, 10);
    else if (a == "--belief-cap") o.belief_cap = std::strtoull(val(), nullptr, 10);
    else if (a == "--belief-model") o.belief_model = val();
    else if (a == "--action-model") o.action_model = val();
    else if (a == "--belief-prior-mix") o.belief_mix = float(std::atof(val()));
    else if (a == "--action-prior-mix") o.action_mix = float(std::atof(val()));
    else if (a == "--belief-prior-temperature") o.belief_temperature = float(std::atof(val()));
    else if (a == "--action-prior-temperature") o.action_temperature = float(std::atof(val()));
    else if (a == "--belief-prior-pool") o.prior_pool = std::strtoull(val(), nullptr, 10);
    else if (a == "--prior-budget-fraction") o.prior_budget_fraction = std::atof(val());
    else if (a == "--max-depth") o.solver.max_depth = std::atoi(val());
    else if (a == "--min-infoset") o.solver.min_infoset = std::atoi(val());
    else if (a == "--setup-fraction") o.solver.setup_fraction = std::atof(val());
    else if (a == "--expand-fraction") o.solver.expand_fraction = std::atof(val());
    else if (a == "--puct-c") o.solver.puct_c = float(std::atof(val()));
    else if (a == "--max-support") o.solver.max_support = std::atoi(val());
    else if (a == "--node-cap") o.solver.node_cap = std::strtoull(val(), nullptr, 10);
    else if (a == "--best-init") o.solver.uniform_init = false;
    else if (a == "--uniform-init") o.solver.uniform_init = true;
    else if (a == "--warm-start") o.solver.warm_start = true;
    else if (a == "--no-gifts") o.solver.gifts = false;
    else if (a == "--no-purify") o.solver.purify = false;
    else if (a == "--self-check") o.self_check = true;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return false;
    }
  }
  if (!std::isfinite(o.belief_mix) || o.belief_mix < 0 || o.belief_mix >= 1 ||
      !std::isfinite(o.action_mix) || o.action_mix < 0 || o.action_mix >= 1 ||
      !std::isfinite(o.belief_temperature) || o.belief_temperature <= 0 ||
      !std::isfinite(o.action_temperature) || o.action_temperature <= 0 ||
      o.prior_pool < 2 || o.prior_pool > 60000 ||
      !std::isfinite(o.prior_budget_fraction) || o.prior_budget_fraction < 0 || o.prior_budget_fraction > 0.25) {
    std::fprintf(stderr, "invalid prior settings: mixtures must be in [0,1), temperatures > 0, pool 2..60000, budget fraction 0..0.25\n");
    return false;
  }
  return true;
}

std::string exe_dir() {
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return ".";
  buf[n] = 0;
  std::string p(buf);
  size_t s = p.rfind('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}

bool is_observation(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s)
    if (!std::strchr("PNBRQKpnbrqk-?", c)) return false;
  return true;
}

// Legal moves from the observation alone: hidden squares are treated as blocked,
// and every legal destination is visible. (En passant needs history; omitted.)
void legal_from_observation(const Obs& o, int us, uint8_t castling, MoveList& out) {
  Position p;
  p.clear();
  for (int c = 0; c < 2; ++c)
    for (int pt = 0; pt < 6; ++pt) {
      Bitboard b = o.pcs[pt] & o.col[c];
      while (b) p.put(pop_lsb(b), c, pt);
    }
  Bitboard hidden = ~o.vis;
  while (hidden) p.put(pop_lsb(hidden), us ^ 1, PAWN);
  p.side = uint8_t(us);
  p.castling = castling;
  p.ep = NO_SQ;
  MoveList all;
  gen_moves(p, all);
  out.n = 0;
  for (int i = 0; i < all.n; ++i)
    if (o.vis & sqbb(mv_to(all.m[i]))) out.push(all.m[i]);
}

// Per-move budget on a `base + increment` clock. The increment is spent almost in
// full on every move, so the clock does not erode; the base time is spread over
// `horizon` of our own moves and never dips into `reserve`. Two hard caps keep a
// slow move from forfeiting: at most half of what is left, and always leaving
// 0.25 s on the clock. With a flat --budget the old behaviour is kept.
double budget_for(double remaining, double increment, const Options& o) {
  double b;
  if (o.budget > 0) {
    b = o.budget;
    if (remaining < 30) b = std::min(b, std::max(0.05, remaining / 25.0));
  } else {
    const double spare = std::max(0.0, remaining - o.reserve);
    b = o.inc_use * increment + spare / std::max(1.0, o.horizon);
  }
  // Three floors, in increasing severity, so one slow move cannot forfeit: half
  // of what is left, a quarter of what is left above a second, and 0.25 s kept
  // back always. Only the last two bind below about 12 s.
  b = std::min(b, std::max(0.03, remaining * 0.5));
  b = std::min(b, std::max(0.03, (remaining - 1.0) * 0.25));
  b = std::min(b, std::max(0.03, remaining - 0.25));
  return std::max(0.03, b);
}

// Longer searches need a little more slack for the last CFR iteration and for I/O.
double margin_for(double budget, const Options& o) {
  return std::max(o.margin, 0.02 * budget);
}

// The pools are allocated untouched, but a full tree must still fit in RAM: the
// server kills a bot over 4 GiB and scores it a loss. Scale the caps so that both
// trees together cannot exceed --mem-mb.
void clamp_memory(Options& o) {
  const double per_tree = double(sizeof(Node)) * double(o.solver.node_cap) +
                          double(sizeof(ActionData)) * double(o.solver.action_cap) +
                          double(sizeof(Infoset)) * double(o.solver.infoset_cap);
  const double limit = double(o.mem_mb) * 1048576.0;
  const double want = 2.0 * per_tree;
  if (want <= limit || limit <= 0) return;
  const double k = limit / want;
  o.solver.node_cap = std::max<size_t>(1 << 12, size_t(double(o.solver.node_cap) * k));
  o.solver.infoset_cap = std::max<size_t>(1 << 10, size_t(double(o.solver.infoset_cap) * k));
  o.solver.action_cap = std::max<size_t>(1 << 14, size_t(double(o.solver.action_cap) * k));
}

Move fallback_move(const std::vector<Position>& P, const Obs& o, int us, uint8_t castling, Rng& rng) {
  MoveList ml;
  if (!P.empty())
    gen_moves(P.front(), ml);
  else
    legal_from_observation(o, us, castling, ml);
  if (ml.n == 0) return NO_MOVE;
  // Prefer the move that is safe in the most sampled positions, then material.
  MaterialEvaluator me;
  int best = 0;
  double best_score = -1e18;
  const size_t samples = std::min<size_t>(P.size(), 32);
  for (int i = 0; i < ml.n; ++i) {
    double score = 0;
    for (size_t k = 0; k < samples; ++k) {
      const Position& s = P[(k * 7919) % P.size()];
      Position q = s;
      make_move(q, ml.m[i]);
      if (mover_king_capturable(q)) {
        score -= 10000;
        continue;
      }
      score -= me.qsearch(q, -100001, 100001, 4);
    }
    score += rng.uniform();  // tie break
    if (score > best_score) best_score = score, best = i;
  }
  return ml.m[best];
}

// Does this binary work at all? build.sh runs it, so a submission cannot ship a
// bot that would fail its first move on the server.
int self_check(Options& opt) {
  init_tables();
  Position p;
  p.set_start();
  MoveList ml;
  gen_moves(p, ml);
  if (ml.n != 20) {
    std::fprintf(stderr, "self-check: %d moves from the start position, expected 20\n", ml.n);
    return 1;
  }
  const std::string want = "RNBQKBNRPPPPPPPP----------------????????????????????????????????";
  const std::string got = obs_string(make_obs(p, WHITE));
  if (got != want) {
    std::fprintf(stderr, "self-check: white's first observation is\n  %s\nexpected\n  %s\n",
                 got.c_str(), want.c_str());
    return 1;
  }
  const Move e2e4 = parse_uci("e2e4");
  if (e2e4 == NO_MOVE || move_uci(e2e4) != "e2e4" || !ml.contains(e2e4)) {
    std::fprintf(stderr, "self-check: e2e4 did not round-trip\n");
    return 1;
  }
  // One real search on the start position, inside a short budget.
  clamp_memory(opt);
  MaterialEvaluator me;
  Solver solver(opt.solver, &me);
  Rng rng(12345);
  TurnStats st;
  std::vector<Position> P{p};
  const uint64_t K = chain_key(0x57484954454B4559ULL, NO_MOVE, obs_hash(make_obs(p, WHITE)));
  const Move m = solver.choose(WHITE, P, K, now_s(), 0.30, rng, st);
  if (m == NO_MOVE || !ml.contains(m)) {
    std::fprintf(stderr, "self-check: search returned no legal move\n");
    return 1;
  }
  std::fprintf(stderr, "self-check ok: %s after %zu nodes, %ld CFR iterations\n",
               move_uci(m).c_str(), st.nodes, st.iterations);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!parse_args(argc, argv, opt)) return 2;
  if (opt.self_check) return self_check(opt);
  std::string line;
  if (!std::getline(std::cin, line)) return 1;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "fow") std::fprintf(stderr, "warning: expected 'fow', got '%s'\n", line.c_str());
  if (!std::getline(std::cin, line)) return 1;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  const int us = (!line.empty() && line[0] == 'b') ? BLACK : WHITE;
  // "w 180 2": colour, base seconds, increment seconds. Anything unparsable keeps
  // the course default, so a missing or odd header still plays a sane clock.
  double base_time = 180.0, increment = 2.0;
  {
    std::istringstream hs(line);
    std::string colour;
    double b = 0, inc = -1;
    if (hs >> colour >> b >> inc) {
      if (std::isfinite(b) && b > 0) base_time = b;
      if (std::isfinite(inc) && inc >= 0) increment = inc;
    }
  }
  std::fprintf(stderr, "%s; playing %s; header '%s'; clock %.3g+%.3g\n", kVersion,
               us == WHITE ? "white" : "black", line.c_str(), base_time, increment);

  init_tables();
  if (opt.seed == 0) opt.seed = std::random_device{}() ^ (uint64_t(getpid()) << 32);
  Rng rng(opt.seed);

  std::unique_ptr<BoardPrior> board_prior;
  std::unique_ptr<ActionPrior> action_prior;
  std::string prior_error;
  if (!opt.belief_model.empty()) {
    board_prior = std::make_unique<BoardPrior>();
    if (!board_prior->load(opt.belief_model, prior_error)) {
      std::fprintf(stderr, "cannot load belief model: %s\n", prior_error.c_str());
      return 2;
    }
    board_prior->reset(us);
  }
  if (!opt.action_model.empty()) {
    action_prior = std::make_unique<ActionPrior>();
    if (!action_prior->load(opt.action_model, prior_error)) {
      std::fprintf(stderr, "cannot load action model: %s\n", prior_error.c_str());
      return 2;
    }
  }
  if (board_prior || action_prior)
    std::fprintf(stderr, "priors: belief mix %.3f T %.2f pool %zu; action mix %.3f T %.2f; native CPU; %.0f%% search budget cap\n",
                 board_prior ? opt.belief_mix : 0, opt.belief_temperature, opt.prior_pool,
                 action_prior ? opt.action_mix : 0, opt.action_temperature, 100 * opt.prior_budget_fraction);

  std::unique_ptr<Evaluator> eval;
  if (opt.eval != "material") {
    std::string path = opt.stockfish.empty() ? exe_dir() + "/stockfish" : opt.stockfish;
    auto sf = std::make_unique<StockfishEvaluator>();
    std::string err;
    if (access(path.c_str(), X_OK) == 0 && sf->start(path, opt.hash_mb, err)) {
      eval = std::move(sf);
    } else {
      // Expected for the upload, which ships no Stockfish: say so plainly, since
      // this line is the first thing in the server's game log.
      std::fprintf(stderr, "no stockfish at %s (%s); using the material evaluator\n",
                   path.c_str(), err.empty() ? "not present" : err.c_str());
      if (opt.eval == "stockfish") return 3;
    }
  }
  if (!eval) eval = std::make_unique<MaterialEvaluator>();
  clamp_memory(opt);
  const double pools_mb =
      2.0 * (double(sizeof(Node)) * double(opt.solver.node_cap) +
             double(sizeof(ActionData)) * double(opt.solver.action_cap) +
             double(sizeof(Infoset)) * double(opt.solver.infoset_cap)) / 1048576.0;
  if (opt.budget > 0)
    std::fprintf(stderr, "budget: flat %.2fs/move\n", opt.budget);
  else
    std::fprintf(stderr, "budget: %.2f*inc + (clock-%.1f)/%.0f per move; first move %.2fs\n",
                 opt.inc_use, opt.reserve, opt.horizon, budget_for(base_time, increment, opt));
  std::fprintf(stderr,
               "leaf evaluator: %s; depth cap %d; min infoset %d; init %s%s; pools %zu nodes / "
               "%zu infosets / %zu actions = %.0f MiB for two trees\n",
               eval->name(), opt.solver.max_depth, opt.solver.min_infoset,
               opt.solver.uniform_init ? "uniform" : "best-child",
               opt.solver.warm_start ? "; warm start" : "", opt.solver.node_cap,
               opt.solver.infoset_cap, opt.solver.action_cap, pools_mb);

  // The pools are reserved before `ready`, while initialisation is still off the
  // clock. If the sandbox refuses them, halve the ceiling and try again rather than
  // dying on an exception, which would lose the game before the first move.
  std::unique_ptr<Solver> solver;
  for (int attempt = 0; attempt < 5 && !solver; ++attempt) {
    try {
      solver = std::make_unique<Solver>(opt.solver, eval.get());
    } catch (const std::bad_alloc&) {
      opt.mem_mb /= 2;
      const size_t before = opt.solver.node_cap;
      clamp_memory(opt);
      std::fprintf(stderr, "allocation of %zu nodes failed; retrying at %zu (--mem-mb %zu)\n",
                   before, opt.solver.node_cap, opt.mem_mb);
    }
  }
  if (!solver) {
    std::fprintf(stderr, "cannot allocate the search trees\n");
    return 4;
  }
  Belief belief;
  belief.reset(us);
  belief.cap = opt.belief_cap;

  std::cout << "ready" << std::endl;

  std::vector<std::string> pending;
  int observations = 0;  // observation k arrives before ply k
  Move last_move = NO_MOVE;
  uint64_t K = 0;
  Obs last_obs{};
  uint8_t our_castling = us == WHITE ? (WK | WQ) : (BK | BQ);

  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (is_observation(line)) {
      pending.push_back(line);
      continue;
    }
    char* end = nullptr;
    const double remaining = std::strtod(line.c_str(), &end);
    if (end == line.c_str()) {
      std::fprintf(stderr, "ignoring unexpected input '%s'\n", line.c_str());
      continue;
    }
    const double t0 = now_s();
    double belief_s = 0;
    double history_prior_s = 0;
    for (const std::string& s : pending) {
      Obs o;
      parse_obs(s, o);
      const uint64_t oh = obs_hash(o);
      if (board_prior && opt.belief_mix > 0 && opt.prior_budget_fraction > 0) {
        const double started = now_s();
        const bool previous_ours = observations > 0 && (observations - 1) % 2 == us;
        try { board_prior->observe(s, previous_ours ? last_move : NO_MOVE); }
        catch (const std::exception& e) {
          std::fprintf(stderr, "disabling belief prior: %s\n", e.what());
          board_prior.reset();
        }
        history_prior_s += now_s() - started;
      }
      if (observations == 0) {
        K = chain_key(us == WHITE ? 0x57484954454B4559ULL : 0x424C41434B4B4559ULL, NO_MOVE, oh);
      } else {
        const int prev_mover = (observations - 1) % 2 == 0 ? WHITE : BLACK;
        BeliefStats bs;
        if (prev_mover == us) {
          bs = belief.after_own_move(last_move, o, rng);
          K = chain_key(K, last_move, oh);
        } else {
          bs = belief.after_opp_move(o, rng);
          K = chain_key(K, NO_MOVE, oh);
        }
        belief_s += bs.seconds;
        if (bs.recovered)
          std::fprintf(stderr, "belief: lost the true position at ply %d; recovered %zu boards\n",
                       observations, bs.after);
      }
      last_obs = o;
      ++observations;
    }
    pending.clear();
    if (!belief.P.empty()) our_castling = belief.P.front().castling & (us == WHITE ? (WK | WQ) : (BK | BQ));
    const double budget = budget_for(remaining, increment, opt);
    TurnPriors priors;
    if (board_prior && opt.belief_mix > 0 && opt.prior_budget_fraction > 0 && !belief.P.empty()) {
      const double started = now_s();
      board_prior->anchor(belief.P.front());
      history_prior_s += now_s() - started;
      priors.board = board_prior.get();
      priors.board_mix = opt.belief_mix;
      priors.board_temperature = opt.belief_temperature;
      priors.board_pool = opt.prior_pool;
      priors.budget_fraction = opt.prior_budget_fraction;
    }
    double action_prior_s = 0;
    if (action_prior && opt.action_mix > 0 && observations > 0) {
      const double started = now_s();
      MoveList actions;
      if (!belief.P.empty()) gen_moves(belief.P.front(), actions);
      else legal_from_observation(last_obs, us, our_castling, actions);
      try {
        const auto probabilities = mixed_probabilities(action_prior->logits(obs_string(last_obs), us, actions),
                                                       opt.action_mix, opt.action_temperature);
        for (int i = 0; i < actions.n; ++i) priors.action_factors.emplace(actions.m[i], actions.n * probabilities[i]);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "disabling action prior: %s\n", e.what());
        action_prior.reset();
        priors.action_factors.clear();
      }
      action_prior_s = now_s() - started;
    }
    const double search_budget =
        std::max(0.02, budget - margin_for(budget, opt) - (now_s() - t0));
    TurnStats st;
    const bool use_priors = priors.board || !priors.action_factors.empty();
    Move m = solver->choose(us, belief.P, K, now_s(), search_budget, rng, st, use_priors ? &priors : nullptr);
    MoveList legal;
    if (!belief.P.empty())
      gen_moves(belief.P.front(), legal);
    else
      legal_from_observation(last_obs, us, our_castling, legal);
    if (m == NO_MOVE || !legal.contains(m)) {
      if (m != NO_MOVE) std::fprintf(stderr, "solver move %s not legal; using fallback\n", move_uci(m).c_str());
      m = fallback_move(belief.P, last_obs, us, our_castling, rng);
      solver->forget();
      st.fallback = true;
    }
    // stdout carries protocol lines only, and a malformed one forfeits: if there is
    // no move at all the game is already lost, so send something well-formed.
    if (m == NO_MOVE) {
      m = legal.n > 0 ? legal.m[0] : parse_uci("a2a3");
      std::fprintf(stderr, "no move available; sending %s\n", move_uci(m).c_str());
    }
    std::cout << "move " << move_uci(m) << std::endl;
    last_move = m;
    if (use_priors)
      std::fprintf(stderr, "prior use: board %zu scored %.4fs%s%s; history %.4fs; action %zu moves %.4fs\n",
                   st.prior_boards, st.prior_s, st.prior_timeout ? " deadline" : "",
                   st.prior_failed ? " uniform-fallback" : "", history_prior_s, priors.action_factors.size(), action_prior_s);
    std::fprintf(stderr,
                 "ply %d %s |P|=%zu%s roots J=%zu (kept %zu, ours kept %zu, new %zu) nodes %zu "
                 "infosets %zu exp %zu (fail %zu) depth %d iters %ld %s pmax %.2f v*=%.3f q=%.3f "
                 "p=%.2f sup %d | belief %.3fs setup %.3fs search %.3fs total %.3fs budget %.3fs "
                 "clock %.1f%s\n",
                 observations - 1, move_uci(m).c_str(), belief.P.size(), belief.approximate ? "~" : "",
                 st.root_infosets, st.retained_roots, st.retained_ours, st.new_roots, st.nodes,
                 st.infosets, st.expansions, st.failed_steps, st.deepest, st.iterations, st.mode,
                 st.p_max, st.v_star, st.value, st.move_prob, st.support, belief_s, st.setup_s,
                 st.search_s, now_s() - t0, budget, remaining, st.fallback ? " FALLBACK" : "");
  }
  return 0;
}
