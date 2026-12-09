// Imperfect-information subgame solving for FoW chess, following Obscuro
// (Zhang & Sandholm, arXiv:2506.01242, Sections 3.1-3.5 and Figs. 8-12):
//
//   1. Build the subgame Gamma from the retained tree of the previous move (KLUSS:
//      our infoset I plus every opponent infoset J touching it) and positions
//      sampled from the belief set P.
//   2. Solve Gamma with PCFR+ (last iterate), using a Resolve/Maxmargin gadget root.
//   3. Expand Gamma with one-sided GT-CFR: one player follows its CFR strategy,
//      the other a PUCT-perturbed one; each expansion evaluates all children of a
//      leaf with one leaf-evaluator call (Stockfish depth 1 in MultiPV mode).
//   4. Repeat 2-3 in parallel (one CFR thread, one expansion thread) until time.
//   5. Purify the strategy at I and sample a move.
//
// Values are always stored from our (the solving player's) perspective.
#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "belief.h"
#include "chess.h"
#include "eval.h"

namespace fow {

struct TurnPriors;

struct SolverConfig {
  int max_depth = 8;             // plies below the subgame root that may be expanded
  int min_infoset = 64;          // MinInfosetSize: sample P until I has this many nodes (paper: 256)
  double setup_fraction = 0.35;  // at most this share of the budget evaluates new root samples
  double expand_fraction = 0.85; // expansion stops here; CFR runs alone for the rest
  bool uniform_init = true;      // new infosets start uniform (paper: best child by heuristic)
  bool warm_start = false;       // keep retained infosets' regrets between moves
  bool gifts = true;             // subtract the gift estimate from alternate values
  bool purify = true;            // paper's purification (Appendix C.8)
  int max_support = 3;
  float puct_c = 1.0f;
  size_t node_cap = 3000000;
  size_t infoset_cap = 400000;
  size_t action_cap = 10000000;
};

constexpr uint32_t NONE = 0xFFFFFFFFu;
enum : uint8_t { F_EXPANDED = 1, F_TERMINAL = 2, F_NEW = 4 };

// No default member initialisers: the pools are allocated uninitialised so that
// untouched capacity costs no memory.
struct Node {
  Position pos;
  uint64_t key[2];   // infoset key of each colour at this node
  float value;       // heuristic (leaf) or terminal value, our perspective
  uint32_t child;    // first child (children are contiguous)
  uint32_t parent;
  uint32_t infoset;  // infoset of the player to move, valid once expanded
  uint16_t nchild;
  uint16_t action;   // index among the parent's children
  uint16_t rootj;    // root opponent infoset this node descends from
  Move move;         // move from the parent
  uint8_t depth;     // plies below the root layer
  uint8_t flags;     // F_*; shared between threads, accessed atomically
};

struct ActionData {
  Move move;
  float regret, pred, strat;  // PCFR+ state; strat is the current (last) iterate
  float cfv;                  // counterfactual value accumulator (CFR thread only)
  float q;                    // last conditional action value (for PUCT)
  uint32_t n;                 // PUCT: times selected while exploring
  uint32_t samples;           // PUCT: running stats of q (two prior samples, -1 and +1)
  float mean, m2;
};

struct Infoset {
  uint64_t key;
  uint32_t offset;   // into the action pool
  uint16_t nact;
  uint8_t player;
  uint8_t depth;
  int32_t parent;          // parent infoset of the same player, -1 at the subgame root
  uint16_t parent_action;  // action at parent, or the root J index for the opponent
  uint32_t visit_stamp;    // CFR bookkeeping
  float reach;             // sum of opponent reach over nodes visited this iteration
  uint32_t visits;         // PUCT N(I)
};

struct RootJ {  // an opponent infoset at the root of the KLUSS subgame
  uint64_t key = 0;
  std::vector<uint32_t> nodes;
  std::vector<float> chance;  // P(h | J), proportional to our blueprint reach
  std::vector<uint32_t> old_nodes;
  float v_alt = 0;   // alternate value (our perspective)
  float alpha = 0;   // Resolve prior alpha(J)
  float y = 0;       // blueprint opponent reach (for alpha)
  float gift = 0;
  bool is_new = false;
  uint32_t gift_infoset = NONE;
  uint16_t gift_action = 0;
  // Resolve enter/exit and Maxmargin regret minimisers (PRM+).
  float res_R[2] = {0, 0}, enter = 0.5f;
  float mm_R = 0, mm_theta = 0, mm = 0;
  float pi = 0;   // opponent probability of playing into J (read by the expander)
  float cfv = 0;  // opponent counterfactual value accumulator
  float w = 0;    // last opponent utility of choosing J (cfv + v_alt)
  // PUCT stats when the opponent explores at the root
  uint32_t n = 0, samples = 2;
  float mean = 0, m2 = 2;
};

class Tree {
 public:
  void allocate(const SolverConfig& cfg);
  void clear();
  uint32_t new_block(uint32_t n);  // NONE if full
  uint32_t find_or_create_infoset(uint64_t key, int player, int depth, int nact, const Move* moves,
                                  const float* q_init, bool uniform, int32_t parent,
                                  uint16_t parent_action, bool* created);

  std::unique_ptr<Node[]> nodes;
  std::unique_ptr<Infoset[]> infosets;
  std::unique_ptr<ActionData[]> acts;
  size_t nn = 0, ncap = 0, ni = 0, icap = 0, na = 0, acap = 0;
  std::unordered_map<uint64_t, uint32_t> imap;
  std::vector<RootJ> roots;
  int us = WHITE;
  uint64_t our_key = 0;
  uint32_t our_infoset = NONE;
  float p_max = 0;
  bool valid = false;
};

struct TurnStats {
  size_t belief = 0, retained_nodes = 0, retained_roots = 0, retained_ours = 0;
  size_t new_roots = 0, root_infosets = 0, nodes = 0, infosets = 0;
  size_t expansions = 0, failed_steps = 0;
  long iterations = 0;
  int support = 0, deepest = 0;
  float p_max = 0, value = 0, move_prob = 0, v_star = 0;
  double setup_s = 0, search_s = 0;
  size_t prior_boards = 0;
  double prior_s = 0;
  bool prior_timeout = false, prior_failed = false;
  bool fallback = false;
  const char* mode = "";
};

class Solver {
 public:
  Solver(const SolverConfig& cfg, Evaluator* eval);
  // Pick our move. P: belief set (we to move); K: our infoset key; the search ends
  // by t_start + budget (steady-clock seconds).
  Move choose(int us, const std::vector<Position>& P, uint64_t K, double t_start, double budget,
              Rng& rng, TurnStats& st, const TurnPriors* priors = nullptr);
  void forget();  // drop the retained tree

 private:
  friend int solver_selftest();  // selftest.cpp: CFR on hand-built games with known equilibria
  void build_from_old(Tree& old, Tree& T, uint64_t K, TurnStats& st);
  float compute_value(Tree& T, uint32_t h);
  bool expand(Tree& T, uint32_t h);
  void seq_parent(Tree& T, uint32_t h, int32_t& parent, uint16_t& pact);
  void cfr_iteration(Tree& T);
  void traverse(Tree& T, int player, uint32_t h, float reach, int32_t seq_i, uint16_t seq_a);
  void update_visited(Tree& T);
  void update_gadget(Tree& T);
  void expander_loop(Tree& T, double t_end, uint64_t seed);
  bool expansion_step(Tree& T, int explorer, Rng& rng);
  int sample_strategy(Tree& T, const Infoset& I, Rng& rng);
  int explore_action(Tree& T, Infoset& I, Rng& rng);
  uint32_t sample_root(Tree& T, Rng& rng, bool explore);
  Move select_move(Tree& T, Rng& rng, TurnStats& st);

  SolverConfig cfg_;
  Evaluator* eval_;
  Tree trees_[2];
  int cur_ = 0;  // trees_[cur_] holds the previous move's tree
  bool have_prev_ = false;
  float v_star_ = 0;
  bool have_vstar_ = false;
  uint64_t turn_ = 0;
  // CFR thread state
  uint32_t stamp_ = 0;
  std::vector<uint32_t> visited_;
  std::vector<float> vals_;
  std::vector<char> stable_;
  bool stable_init_ = false;
  std::atomic<bool> stop_expand_{false};
  std::atomic<size_t> expansions_{0}, failed_{0};
  int deepest_ = 0;
  uint32_t root_visits_ = 0;  // expansion thread only
  const TurnPriors* turn_priors_ = nullptr;  // immutable until the expander joins
};

}  // namespace fow
