#include "solver.h"
#include "priors.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <unordered_set>

namespace fow {

namespace {

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// The CFR thread writes strategies and values that the expansion thread reads, and
// the expansion thread publishes nodes the CFR thread walks. Relaxed atomics for the
// floats, release/acquire for the node flags (children and infoset are written
// before F_EXPANDED is released).
inline float aload(const float* p) {
  float v;
  __atomic_load(p, &v, __ATOMIC_RELAXED);
  return v;
}
inline void astore(float* p, float v) { __atomic_store(p, &v, __ATOMIC_RELAXED); }
inline uint8_t fload(const uint8_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void fstore(uint8_t* p, uint8_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void fclear(uint8_t* p, uint8_t bits) { __atomic_fetch_and(p, uint8_t(~bits), __ATOMIC_RELAXED); }

inline uint64_t imap_key(uint64_t key, int player) {
  return key ^ (player == WHITE ? 0x7F4A7C159E3779B9ULL : 0x94D049BB133111EBULL);
}

}  // namespace

// ------------------------------------------------------------------ Tree
void Tree::allocate(const SolverConfig& cfg) {
  ncap = cfg.node_cap;
  icap = cfg.infoset_cap;
  acap = cfg.action_cap;
  nodes.reset(new Node[ncap]);
  infosets.reset(new Infoset[icap]);
  acts.reset(new ActionData[acap]);
  clear();
}

void Tree::clear() {
  nn = ni = na = 0;
  imap.clear();
  roots.clear();
  our_infoset = NONE;
  p_max = 0;
  valid = false;
}

uint32_t Tree::new_block(uint32_t n) {
  if (nn + n > ncap) return NONE;
  uint32_t b = uint32_t(nn);
  nn += n;
  return b;
}

uint32_t Tree::find_or_create_infoset(uint64_t key, int player, int depth, int nact,
                                      const Move* moves, const float* q_init, bool uniform,
                                      int32_t parent, uint16_t parent_action, bool* created) {
  const uint64_t mk = imap_key(key, player);
  auto it = imap.find(mk);
  if (it != imap.end() && infosets[it->second].nact == nact) {
    if (created) *created = false;
    return it->second;
  }
  if (ni >= icap || na + size_t(nact) > acap) return NONE;
  const uint32_t idx = uint32_t(ni);
  Infoset& I = infosets[idx];
  I.key = key;
  I.offset = uint32_t(na);
  I.nact = uint16_t(nact);
  I.player = uint8_t(player);
  I.depth = uint8_t(depth);
  I.parent = parent;
  I.parent_action = parent_action;
  I.visit_stamp = 0;
  I.reach = 0;
  I.visits = 0;
  int best = 0;
  for (int a = 1; a < nact; ++a)
    if (q_init[a] > q_init[best]) best = a;
  for (int a = 0; a < nact; ++a) {
    ActionData& A = acts[na + a];
    A.move = moves[a];
    A.regret = A.pred = A.cfv = 0;
    A.strat = uniform ? 1.0f / float(nact) : (a == best ? 1.0f : 0.0f);
    A.q = q_init[a];
    A.n = 0;
    A.samples = 2;  // prior samples -1 and +1
    A.mean = 0;
    A.m2 = 2;
  }
  na += size_t(nact);
  ++ni;
  if (it == imap.end()) imap.emplace(mk, idx);  // (a size mismatch means a key collision)
  if (created) *created = true;
  return idx;
}

// ------------------------------------------------------------------ Solver
Solver::Solver(const SolverConfig& cfg, Evaluator* eval) : cfg_(cfg), eval_(eval) {
  trees_[0].allocate(cfg_);
  trees_[1].allocate(cfg_);
}

void Solver::forget() {
  have_prev_ = false;
  trees_[cur_].clear();
}

void Solver::seq_parent(Tree& T, uint32_t h, int32_t& parent, uint16_t& pact) {
  const Node& n = T.nodes[h];
  if (n.depth >= 2) {  // plies alternate: the same player last moved at the grandparent
    const Node& p = T.nodes[n.parent];
    const Node& g = T.nodes[p.parent];
    parent = int32_t(g.infoset);
    pact = p.action;
  } else {
    parent = -1;
    pact = n.depth == 1 ? n.rootj : 0;  // opponent: its root choice J; us: the empty sequence
  }
}

bool Solver::expand(Tree& T, uint32_t h) {
  Node& n = T.nodes[h];
  MoveList ml;
  gen_moves_sorted(n.pos, ml);
  const int mover = n.pos.side, other = mover ^ 1;
  if (ml.n == 0) {  // no legal move: the side to move loses
    n.value = mover == T.us ? -1.0f : 1.0f;
    fstore(&n.flags, F_TERMINAL);
    return true;
  }
  const uint32_t base = T.new_block(uint32_t(ml.n));
  if (base == NONE) return false;
  uint8_t term[256];
  float vals[256], qinit[256];
  for (int i = 0; i < ml.n; ++i) {
    Node& c = T.nodes[base + i];
    c.pos = n.pos;
    make_move(c.pos, ml.m[i]);
    c.move = ml.m[i];
    c.parent = h;
    c.action = uint16_t(i);
    c.depth = uint8_t(n.depth + 1);
    c.rootj = n.rootj;
    c.child = NONE;
    c.nchild = 0;
    c.infoset = NONE;
    c.key[0] = c.key[1] = 0;
    c.flags = 0;
    term[i] = 0;
    vals[i] = 0;
    if (mover_king_capturable(c.pos)) {  // leaving the king capturable loses at once
      term[i] = 1;
      c.value = mover == T.us ? -1.0f : 1.0f;
      c.flags = F_TERMINAL;
      continue;
    }
    MoveList reply;
    gen_moves(c.pos, reply);
    if (reply.n == 0) {  // the opponent has no legal move and loses
      term[i] = 1;
      c.value = mover == T.us ? 1.0f : -1.0f;
      c.flags = F_TERMINAL;
      continue;
    }
    c.key[mover] = chain_key(n.key[mover], ml.m[i], obs_hash(make_obs(c.pos, mover)));
    c.key[other] = chain_key(n.key[other], NO_MOVE, obs_hash(make_obs(c.pos, other)));
  }
  eval_->eval_children(n.pos, ml.m, ml.n, term, vals);
  for (int i = 0; i < ml.n; ++i) {
    Node& c = T.nodes[base + i];
    if (!term[i]) c.value = mover == T.us ? vals[i] : -vals[i];
    qinit[i] = mover == T.us ? c.value : -c.value;
  }
  int32_t parent;
  uint16_t pact;
  seq_parent(T, h, parent, pact);
  const uint32_t I = T.find_or_create_infoset(n.key[mover], mover, n.depth, ml.n, ml.m, qinit,
                                              cfg_.uniform_init, parent, pact, nullptr);
  if (I == NONE) {
    T.nn = base;  // nothing was published yet
    return false;
  }
  n.child = base;
  n.nchild = uint16_t(ml.n);
  n.infoset = I;
  fstore(&n.flags, F_EXPANDED | F_NEW);
  expansions_.fetch_add(1, std::memory_order_relaxed);
  if (n.depth + 1 > deepest_) deepest_ = n.depth + 1;
  return true;
}

// ---------------------------------------------------------------- equilibrium
void Solver::traverse(Tree& T, int player, uint32_t h, float reach, int32_t seq_i, uint16_t seq_a) {
  Node& n = T.nodes[h];
  const uint8_t f = fload(&n.flags);
  if (f & F_NEW) fclear(&n.flags, F_NEW);
  if (!(f & F_EXPANDED) || (f & F_TERMINAL)) {  // leaf: credit the player's last sequence
    const float v = reach * (player == T.us ? n.value : -n.value);
    if (seq_i >= 0)
      T.acts[T.infosets[seq_i].offset + seq_a].cfv += v;
    else if (player != T.us)
      T.roots[seq_a].cfv += v;
    return;
  }
  Infoset& I = T.infosets[n.infoset];
  const uint32_t nc = n.nchild, c0 = n.child;
  if (I.player == player) {
    if (I.visit_stamp != stamp_) {
      I.visit_stamp = stamp_;
      I.reach = 0;
      visited_.push_back(n.infoset);
    }
    I.reach += reach;
    for (uint32_t a = 0; a < nc; ++a) traverse(T, player, c0 + a, reach, int32_t(n.infoset), uint16_t(a));
  } else {
    const ActionData* A = &T.acts[I.offset];
    for (uint32_t a = 0; a < nc; ++a) {
      const float p = A[a].strat;  // only this thread writes strategies
      if (p > 0) traverse(T, player, c0 + a, reach * p, seq_i, seq_a);
    }
  }
}

// Visited infosets are processed in reverse first-visit order, which is bottom-up:
// an infoset is always first reached through its parent infoset.
void Solver::update_visited(Tree& T) {
  float theta[256];
  for (size_t k = visited_.size(); k-- > 0;) {
    Infoset& I = T.infosets[visited_[k]];
    ActionData* A = &T.acts[I.offset];
    const int na = I.nact;
    float v = 0;
    for (int a = 0; a < na; ++a) v += A[a].strat * A[a].cfv;
    if (I.parent >= 0)
      T.acts[T.infosets[I.parent].offset + I.parent_action].cfv += v;
    else if (I.player != T.us)
      T.roots[I.parent_action].cfv += v;
    // Predictive regret matching+ (prediction = last instantaneous regret).
    float sum = 0;
    for (int a = 0; a < na; ++a) {
      const float r = A[a].cfv - v;
      float R = A[a].regret + r;
      if (R < 0) R = 0;
      A[a].regret = R;
      A[a].pred = r;
      float t = R + r;
      if (t < 0) t = 0;
      theta[a] = t;
      sum += t;
    }
    if (sum > 0)
      for (int a = 0; a < na; ++a) astore(&A[a].strat, theta[a] / sum);
    if (I.reach > 1e-12f) {
      const float inv = 1.0f / I.reach;
      for (int a = 0; a < na; ++a) astore(&A[a].q, A[a].cfv * inv);
    }
    for (int a = 0; a < na; ++a) A[a].cfv = 0;
  }
  visited_.clear();
}

// Root gadget: Resolve (chance picks J ~ alpha, the opponent enters or takes v_alt)
// and Maxmargin (the opponent picks J); mixed by p_max as in Fig. 10.
void Solver::update_gadget(Tree& T) {
  float vmm = 0;
  for (auto& J : T.roots) {
    J.w = J.cfv + J.v_alt;  // opponent's gain from playing into J rather than exiting
    vmm += J.mm * J.w;
  }
  float pmax = 0, sum_mm = 0;
  for (auto& J : T.roots) {
    const float ve = J.enter * J.w;
    const float re = J.w - ve, rx = -ve;
    J.res_R[0] = std::max(0.0f, J.res_R[0] + re);
    J.res_R[1] = std::max(0.0f, J.res_R[1] + rx);
    const float te = std::max(0.0f, J.res_R[0] + re), tx = std::max(0.0f, J.res_R[1] + rx);
    if (te + tx > 0) J.enter = te / (te + tx);
    pmax = std::max(pmax, J.enter);
    const float r = J.w - vmm;
    J.mm_R = std::max(0.0f, J.mm_R + r);
    J.mm_theta = std::max(0.0f, J.mm_R + r);
    sum_mm += J.mm_theta;
    J.cfv = 0;
  }
  if (sum_mm > 0)
    for (auto& J : T.roots) J.mm = J.mm_theta / sum_mm;
  T.p_max = pmax;
  for (auto& J : T.roots) astore(&J.pi, pmax * J.alpha * J.enter + (1 - pmax) * J.mm);
}

void Solver::cfr_iteration(Tree& T) {
  for (int player : {T.us, T.us ^ 1}) {
    ++stamp_;
    visited_.clear();
    for (uint32_t j = 0; j < T.roots.size(); ++j) {
      RootJ& J = T.roots[j];
      const float wj = player == T.us ? J.pi : 1.0f;
      if (wj <= 0) continue;
      for (size_t k = 0; k < J.nodes.size(); ++k) {
        const float r = wj * J.chance[k];
        if (r > 0) traverse(T, player, J.nodes[k], r, -1, uint16_t(j));
      }
    }
    update_visited(T);
    if (player != T.us) update_gadget(T);
  }
}

// ---------------------------------------------------------------- expansion
int Solver::sample_strategy(Tree& T, const Infoset& I, Rng& rng) {
  const ActionData* A = &T.acts[I.offset];
  float p[256], sum = 0;
  for (int a = 0; a < I.nact; ++a) sum += (p[a] = aload(&A[a].strat));
  if (sum <= 0) return int(rng.below(I.nact));
  float u = float(rng.uniform()) * sum, acc = 0;
  for (int a = 0; a < I.nact; ++a) {
    acc += p[a];
    if (u < acc) return a;
  }
  return I.nact - 1;
}

// Exploring player's strategy: 1/2 uniform over the current support, 1/2 PUCT
// argmax of q + C * var * sqrt(N(I)) / (1 + N(I, a)) (Appendix C.4).
int Solver::explore_action(Tree& T, Infoset& I, Rng& rng) {
  ActionData* A = &T.acts[I.offset];
  const int na = I.nact;
  I.visits += 1;
  for (int a = 0; a < na; ++a) {
    const float q = aload(&A[a].q);
    A[a].samples += 1;
    const float d = q - A[a].mean;
    A[a].mean += d / float(A[a].samples);
    A[a].m2 += d * (q - A[a].mean);
  }
  int pick;
  if (rng.uniform() < 0.5) {
    int idx[256], cnt = 0;
    for (int a = 0; a < na; ++a)
      if (aload(&A[a].strat) > 0) idx[cnt++] = a;
    pick = cnt ? idx[rng.below(cnt)] : int(rng.below(na));
  } else {
    const float sq = std::sqrt(float(I.visits));
    float bv = -1e30f;
    pick = 0;
    for (int a = 0; a < na; ++a) {
      const float var = A[a].m2 / float(A[a].samples);
      float bonus = cfg_.puct_c * var * sq / (1.0f + float(A[a].n));
      if (turn_priors_ && I.player == T.us && I.key == T.our_key) {
        auto found = turn_priors_->action_factors.find(A[a].move);
        if (found != turn_priors_->action_factors.end()) bonus *= found->second;
      }
      const float v = aload(&A[a].q) + bonus;
      if (v > bv) bv = v, pick = a;
    }
  }
  A[pick].n += 1;
  return pick;
}

uint32_t Solver::sample_root(Tree& T, Rng& rng, bool explore) {
  const size_t m = T.roots.size();
  if (!explore) {
    float sum = 0;
    for (auto& J : T.roots) sum += aload(&J.pi);
    if (sum <= 0) return uint32_t(rng.below(m));
    float u = float(rng.uniform()) * sum, acc = 0;
    for (size_t j = 0; j < m; ++j) {
      acc += aload(&T.roots[j].pi);
      if (u < acc) return uint32_t(j);
    }
    return uint32_t(m - 1);
  }
  const uint32_t root_visits = ++root_visits_;
  for (auto& J : T.roots) {  // opponent's root utilities w(J) as PUCT samples
    const float q = aload(&J.w);
    J.samples += 1;
    const float d = q - J.mean;
    J.mean += d / float(J.samples);
    J.m2 += d * (q - J.mean);
  }
  uint32_t pick = 0;
  if (rng.uniform() < 0.5) {
    std::vector<uint32_t> sup;
    for (size_t j = 0; j < m; ++j)
      if (aload(&T.roots[j].pi) > 0) sup.push_back(uint32_t(j));
    pick = sup.empty() ? uint32_t(rng.below(m)) : sup[rng.below(sup.size())];
  } else {
    const float sq = std::sqrt(float(root_visits));
    float bv = -1e30f;
    for (size_t j = 0; j < m; ++j) {
      const RootJ& J = T.roots[j];
      const float v = aload(&J.w) + cfg_.puct_c * (J.m2 / float(J.samples)) * sq / (1.0f + float(J.n));
      if (v > bv) bv = v, pick = uint32_t(j);
    }
  }
  T.roots[pick].n += 1;
  return pick;
}

bool Solver::expansion_step(Tree& T, int explorer, Rng& rng) {
  if (T.roots.empty()) return false;
  const uint32_t j = sample_root(T, rng, explorer != T.us);
  const RootJ& J = T.roots[j];
  uint32_t h = J.nodes[0];
  if (J.nodes.size() > 1) {  // chance node: h ~ P(h | J)
    float u = float(rng.uniform()), acc = 0;
    for (size_t k = 0; k < J.nodes.size(); ++k) {
      acc += J.chance[k];
      h = J.nodes[k];
      if (u < acc) break;
    }
  }
  for (;;) {
    Node& n = T.nodes[h];
    const uint8_t f = fload(&n.flags);
    if (f & F_TERMINAL) return false;
    if (!(f & F_EXPANDED)) break;
    if (f & F_NEW) return false;  // wait until CFR has seen it
    Infoset& I = T.infosets[n.infoset];
    const int a = I.player == explorer ? explore_action(T, I, rng) : sample_strategy(T, I, rng);
    h = n.child + uint32_t(a);
  }
  if (T.nodes[h].depth >= cfg_.max_depth) return false;
  return expand(T, h);
}

void Solver::expander_loop(Tree& T, double t_end, uint64_t seed) {
  Rng rng(seed);
  int explorer = T.us;
  int fails = 0;
  while (!stop_expand_.load(std::memory_order_relaxed) && now_s() < t_end) {
    explorer ^= 1;  // alternate the exploring player every step
    if (expansion_step(T, explorer, rng)) {
      fails = 0;
      continue;
    }
    failed_.fetch_add(1, std::memory_order_relaxed);
    if (T.nn + 512 > T.ncap || T.ni + 2 > T.icap || T.na + 512 > T.acap) break;  // pools full
    if (++fails > 64) {
      std::this_thread::yield();
      fails = 0;
    }
  }
}

// ---------------------------------------------------------------- turn setup
float Solver::compute_value(Tree& T, uint32_t h) {
  const Node& n = T.nodes[h];
  if (!(n.flags & F_EXPANDED) || (n.flags & F_TERMINAL)) return vals_[h] = n.value;
  const ActionData* A = &T.acts[T.infosets[n.infoset].offset];
  float v = 0;
  for (uint32_t a = 0; a < n.nchild; ++a) v += A[a].strat * compute_value(T, n.child + a);
  return vals_[h] = v;
}

void Solver::build_from_old(Tree& old, Tree& T, uint64_t K, TurnStats& st) {
  const int us = old.us, them = us ^ 1;
  vals_.assign(old.nn, 0.0f);
  for (auto& J : old.roots)
    for (uint32_t h : J.nodes) compute_value(old, h);
  {  // v*: value of our infoset in the previous search
    double num = 0, den = 0;
    for (auto& J : old.roots)
      for (size_t k = 0; k < J.nodes.size(); ++k)
        if (old.nodes[J.nodes[k]].key[us] == old.our_key) {
          const double r = double(J.pi) * J.chance[k];
          num += r * vals_[J.nodes[k]];
          den += r;
        }
    if (den > 0) {
      v_star_ = float(num / den);
      have_vstar_ = true;
    }
  }
  // Nodes two plies below the old root, with our blueprint reach w and the
  // opponent's blueprint reach y; plus depth-1 opponent infoset sums for gifts.
  struct Cand {
    uint32_t h2;
    float w, y;
    uint32_t I1;
    uint16_t a1;
  };
  std::vector<Cand> cands;
  std::unordered_map<uint32_t, std::pair<double, std::vector<double>>> gsum;  // I1 -> (W, S[a])
  for (uint32_t j = 0; j < old.roots.size(); ++j) {
    const RootJ& J = old.roots[j];
    for (size_t k = 0; k < J.nodes.size(); ++k) {
      const Node& n0 = old.nodes[J.nodes[k]];
      if (!(n0.flags & F_EXPANDED) || (n0.flags & F_TERMINAL)) continue;
      const ActionData* A0 = &old.acts[old.infosets[n0.infoset].offset];
      for (uint32_t a0 = 0; a0 < n0.nchild; ++a0) {
        const Node& n1 = old.nodes[n0.child + a0];
        if (!(n1.flags & F_EXPANDED) || (n1.flags & F_TERMINAL)) continue;
        const float w1 = J.chance[k] * A0[a0].strat;
        const ActionData* A1 = &old.acts[old.infosets[n1.infoset].offset];
        if (cfg_.gifts) {
          auto& g = gsum[n1.infoset];
          if (g.second.empty()) g.second.assign(n1.nchild, 0.0);
          g.first += w1;
          for (uint32_t a1 = 0; a1 < n1.nchild; ++a1) g.second[a1] += double(w1) * vals_[n1.child + a1];
        }
        for (uint32_t a1 = 0; a1 < n1.nchild; ++a1) {
          const uint32_t h2 = n1.child + a1;
          if (old.nodes[h2].flags & F_TERMINAL) continue;
          cands.push_back({h2, w1, J.pi * A1[a1].strat, n1.infoset, uint16_t(a1)});
        }
      }
    }
  }
  // KLUSS root layer: our infoset I and every opponent infoset J that touches it.
  std::unordered_set<uint64_t> jkeys;
  for (const Cand& c : cands)
    if (old.nodes[c.h2].key[us] == K) jkeys.insert(old.nodes[c.h2].key[them]);
  if (jkeys.empty()) return;
  std::unordered_map<uint64_t, uint32_t> jindex;
  for (const Cand& c : cands) {
    const uint64_t jk = old.nodes[c.h2].key[them];
    if (!jkeys.count(jk)) continue;
    if (T.roots.size() >= 60000 && !jindex.count(jk)) continue;  // rootj is 16-bit
    auto ins = jindex.emplace(jk, uint32_t(T.roots.size()));
    if (ins.second) {
      T.roots.emplace_back();
      T.roots.back().key = jk;
      T.roots.back().gift_infoset = c.I1;
      T.roots.back().gift_action = c.a1;
    }
    RootJ& R = T.roots[ins.first->second];
    R.old_nodes.push_back(c.h2);
    R.chance.push_back(c.w);
    R.y = std::max(R.y, c.y);
  }
  for (RootJ& R : T.roots) {
    double W = 0;
    for (float w : R.chance) W += w;
    if (W <= 0) {
      for (float& w : R.chance) w = 1.0f / float(R.chance.size());
    } else {
      for (float& w : R.chance) w = float(w / W);
    }
    double u = 0;
    for (size_t k = 0; k < R.old_nodes.size(); ++k) u += double(R.chance[k]) * vals_[R.old_nodes[k]];
    R.gift = 0;
    if (cfg_.gifts && R.gift_infoset != NONE) {
      auto it = gsum.find(R.gift_infoset);
      if (it != gsum.end() && it->second.first > 0) {
        const auto& S = it->second.second;
        const double W1 = it->second.first;
        const ActionData* A1 = &old.acts[old.infosets[R.gift_infoset].offset];
        double avg = 0;
        for (size_t a = 0; a < S.size(); ++a) avg += double(A1[a].strat) * S[a] / W1;
        R.gift = float(std::max(0.0, S[R.gift_action] / W1 - avg));
      }
    }
    R.v_alt = float(u) - R.gift;
  }
  // Copy the retained subtrees breadth-first (children stay contiguous).
  std::vector<std::pair<uint32_t, uint32_t>> queue;
  for (uint32_t j = 0; j < T.roots.size(); ++j) {
    RootJ& R = T.roots[j];
    for (uint32_t o : R.old_nodes) {
      const uint32_t n = T.new_block(1);
      if (n == NONE) break;
      Node& d = T.nodes[n];
      d = old.nodes[o];
      d.parent = NONE;
      d.action = 0;
      d.depth = 0;
      d.rootj = uint16_t(j);
      d.flags = old.nodes[o].flags & F_TERMINAL;
      R.nodes.push_back(n);
      queue.push_back({o, n});
      if (d.key[us] == K) ++st.retained_ours;
    }
    R.chance.resize(R.nodes.size());
  }
  float qinit[256];
  Move moves[256];
  for (size_t qi = 0; qi < queue.size(); ++qi) {
    const uint32_t o = queue[qi].first, n = queue[qi].second;
    const Node& on = old.nodes[o];
    if (!(on.flags & F_EXPANDED) || (on.flags & F_TERMINAL)) continue;
    Node& dn = T.nodes[n];
    const int mover = dn.pos.side;
    for (uint32_t a = 0; a < on.nchild; ++a) {
      const Node& oc = old.nodes[on.child + a];
      moves[a] = oc.move;
      qinit[a] = mover == us ? oc.value : -oc.value;
    }
    // The infoset first: its parent sequence comes from already-copied ancestors.
    int32_t parent;
    uint16_t pact;
    seq_parent(T, n, parent, pact);
    bool created = false;
    const uint32_t I = T.find_or_create_infoset(dn.key[mover], mover, dn.depth, on.nchild, moves,
                                                qinit, cfg_.uniform_init, parent, pact, &created);
    if (I == NONE) continue;  // out of infoset capacity: stays a leaf
    const uint32_t base = T.new_block(on.nchild);
    if (base == NONE) continue;  // out of node capacity: stays a leaf
    for (uint32_t a = 0; a < on.nchild; ++a) {
      Node& c = T.nodes[base + a];
      c = old.nodes[on.child + a];
      c.parent = n;
      c.action = uint16_t(a);
      c.depth = uint8_t(dn.depth + 1);
      c.rootj = dn.rootj;
      c.flags = c.flags & F_TERMINAL;
      c.child = NONE;
      c.nchild = 0;
      c.infoset = NONE;
      queue.push_back({on.child + a, base + a});
    }
    dn.child = base;
    dn.nchild = on.nchild;
    if (created && cfg_.warm_start) {  // carry regrets and strategy over
      const Infoset& OI = old.infosets[on.infoset];
      for (uint32_t a = 0; a < on.nchild; ++a) {
        const ActionData& src = old.acts[OI.offset + a];
        ActionData& dst = T.acts[T.infosets[I].offset + a];
        dst.regret = src.regret;
        dst.pred = src.pred;
        dst.strat = src.strat;
        dst.q = src.q;
      }
    }
    dn.infoset = I;
    dn.flags = F_EXPANDED | F_NEW;
  }
  st.retained_nodes = T.nn;
  st.retained_roots = T.roots.size();
}

// ---------------------------------------------------------------- move choice
Move Solver::select_move(Tree& T, Rng& rng, TurnStats& st) {
  if (T.our_infoset == NONE) return NO_MOVE;
  const Infoset& I = T.infosets[T.our_infoset];
  const ActionData* A = &T.acts[I.offset];
  const int na = I.nact;
  int best = 0;
  for (int a = 1; a < na; ++a)
    if (A[a].strat > A[best].strat) best = a;
  std::vector<float> play(na, 0.0f);
  if (!cfg_.purify) {
    for (int a = 0; a < na; ++a) play[a] = A[a].strat;
  } else if (T.p_max <= 0) {
    // Maxmargin regime (every margin non-negative): mix among stable actions.
    std::vector<int> S;
    for (int a = 0; a < na; ++a)
      if (a != best && stable_init_ && stable_[a] && A[a].strat > 0) S.push_back(a);
    std::sort(S.begin(), S.end(), [&](int x, int y) { return A[x].strat > A[y].strat; });
    if (int(S.size()) > cfg_.max_support - 1) S.resize(size_t(std::max(0, cfg_.max_support - 1)));
    float rest = 1.0f;
    for (int a : S) play[a] = A[a].strat, rest -= A[a].strat;
    play[best] = std::max(rest, A[best].strat);
  } else {
    play[best] = 1.0f;  // Resolve regime: purify completely
  }
  float sum = 0;
  for (float p : play) sum += p;
  int pick = best;
  if (sum > 0) {
    float u = float(rng.uniform()) * sum, acc = 0;
    for (int a = 0; a < na; ++a) {
      acc += play[a];
      if (play[a] > 0 && u < acc) {
        pick = a;
        break;
      }
    }
  }
  int support = 0;
  for (float p : play) support += p > 0;
  st.support = support;
  st.move_prob = A[pick].strat;
  st.value = A[pick].q;
  return A[pick].move;
}

Move Solver::choose(int us, const std::vector<Position>& P, uint64_t K, double t_start,
                    double budget, Rng& rng, TurnStats& st, const TurnPriors* priors) {
  turn_priors_ = priors;
  ++turn_;
  Tree& old = trees_[cur_];
  Tree& T = trees_[cur_ ^ 1];
  T.clear();
  T.us = us;
  T.our_key = K;
  st.belief = P.size();
  expansions_ = 0;
  failed_ = 0;
  deepest_ = 0;
  root_visits_ = 0;
  stable_init_ = false;
  if (have_prev_ && old.valid && old.us == us) build_from_old(old, T, K, st);
  const int them = us ^ 1;
  // Our infoset among the retained roots.
  std::vector<uint32_t> ours;
  HashSet in_ours;
  in_ours.reset(P.size() + 64);
  for (auto& J : T.roots)
    for (uint32_t h : J.nodes)
      if (T.nodes[h].key[us] == K) {
        ours.push_back(h);
        in_ours.insert(pos_hash(T.nodes[h].pos));
      }
  // Step 1 (cont.): sample positions from P until I has MinInfosetSize nodes. The
  // opponent is assumed to have perfect information at a new sample: J = {s}.
  const size_t target = std::min(P.size(), size_t(cfg_.min_infoset));
  const double setup_end = t_start + cfg_.setup_fraction * budget;
  if (ours.size() < target) {
    std::vector<uint32_t> order(P.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    size_t prepared = 0;
    if (priors && priors->board) {
      PriorSamplingStats ps;
      prepared = order_beliefs(P, order, *priors, rng,
          std::min(setup_end, t_start + priors->budget_fraction * budget), ps);
      st.prior_boards = ps.scored;
      st.prior_s = ps.seconds;
      st.prior_timeout = ps.timed_out;
      st.prior_failed = ps.failed;
    }
    for (size_t i = 0; i < order.size() && ours.size() < target && T.roots.size() < 65535; ++i) {
      if (i >= prepared) std::swap(order[i], order[i + rng.below(order.size() - i)]);
      const Position& s = P[order[i]];
      if (in_ours.contains(pos_hash(s))) continue;
      if (!ours.empty() && now_s() > setup_end) break;
      const uint32_t h = T.new_block(1);
      if (h == NONE) break;
      Node& n = T.nodes[h];
      n.pos = s;
      n.key[us] = K;
      n.key[them] = mix64(K ^ pos_hash(s) ^ (turn_ * 0x9E3779B97F4A7C15ULL) ^ 0xA5A5A5A5ULL);
      n.value = 0;
      n.child = NONE;
      n.parent = NONE;
      n.infoset = NONE;
      n.nchild = 0;
      n.action = 0;
      n.rootj = uint16_t(T.roots.size());
      n.move = NO_MOVE;
      n.depth = 0;
      n.flags = 0;
      T.roots.emplace_back();
      RootJ& R = T.roots.back();
      R.key = n.key[them];
      R.nodes.push_back(h);
      R.chance.push_back(1.0f);
      R.is_new = true;
      if (!expand(T, h)) {  // evaluating s also gives its heuristic value
        T.roots.pop_back();
        T.nn = h;
        break;
      }
      float v = -1.0f;
      for (uint32_t a = 0; a < n.nchild; ++a) v = std::max(v, T.nodes[n.child + a].value);
      n.value = v;
      R.v_alt = have_vstar_ ? std::min(v, v_star_) : v;
      ours.push_back(h);
      in_ours.insert(pos_hash(s));
      ++st.new_roots;
    }
  }
  st.root_infosets = T.roots.size();
  if (T.roots.empty() || ours.empty()) {
    st.fallback = true;
    have_prev_ = false;
    turn_priors_ = nullptr;
    return NO_MOVE;
  }
  // Resolve prior alpha(J) = (y(J)/sum y + 1/m) / 2 (Appendix C.3).
  {
    double ysum = 0;
    for (auto& J : T.roots) ysum += J.y;
    const double m = double(T.roots.size());
    for (auto& J : T.roots) {
      J.alpha = ysum > 0 ? float(0.5 * (J.y / ysum + 1.0 / m)) : float(1.0 / m);
      J.mm = float(1.0 / m);
      J.enter = 0.5f;
      J.res_R[0] = J.res_R[1] = 0;
      J.mm_R = 0;
      J.cfv = 0;
      J.w = 0;
      J.pi = 0.5f * J.alpha * J.enter + 0.5f * J.mm;
    }
    T.p_max = 0.5f;
  }
  // Our decision infoset must exist before the threads start.
  {
    auto it = T.imap.find(imap_key(K, us) );
    if (it == T.imap.end()) {
      for (uint32_t h : ours)
        if (!(T.nodes[h].flags & F_EXPANDED)) {
          if (expand(T, h)) break;
        }
      it = T.imap.find(imap_key(K, us));
    }
    if (it == T.imap.end()) {
      st.fallback = true;
      have_prev_ = false;
      turn_priors_ = nullptr;
      return NO_MOVE;
    }
    T.our_infoset = it->second;
    stable_.assign(T.infosets[T.our_infoset].nact, 1);
  }
  T.valid = true;
  st.setup_s = now_s() - t_start;
  // Steps 2-4: CFR on this thread, expansion on another, until the budget runs out.
  const double t_expand_end = t_start + cfg_.expand_fraction * budget;
  const double t_end = t_start + budget;
  const double t_half = t_start + 0.5 * budget;
  stop_expand_ = false;
  std::thread expander(&Solver::expander_loop, this, std::ref(T), t_expand_end, rng.next());
  double iter_cost = 0;
  for (;;) {
    const double t0 = now_s();
    if (t0 + iter_cost > t_end) break;
    cfr_iteration(T);
    ++st.iterations;
    const double t1 = now_s();
    iter_cost = 0.7 * iter_cost + 0.3 * (t1 - t0);
    if (t1 >= t_half) {  // track "stable" actions for purification
      const Infoset& I = T.infosets[T.our_infoset];
      const ActionData* A = &T.acts[I.offset];
      for (int a = 0; a < I.nact; ++a) {
        const bool in = A[a].strat > 0;
        stable_[a] = stable_init_ ? char(stable_[a] && in) : char(in);
      }
      stable_init_ = true;
    }
  }
  stop_expand_ = true;
  expander.join();
  if (st.iterations == 0) cfr_iteration(T), ++st.iterations;
  st.search_s = now_s() - t_start - st.setup_s;
  st.expansions = expansions_.load();
  st.failed_steps = failed_.load();
  st.deepest = deepest_;
  st.nodes = T.nn;
  st.infosets = T.ni;
  st.p_max = T.p_max;
  st.v_star = v_star_;
  st.mode = T.p_max <= 0 ? "maxmargin" : "resolve";
  const Move m = select_move(T, rng, st);
  cur_ ^= 1;
  have_prev_ = m != NO_MOVE;
  turn_priors_ = nullptr;
  return m;
}

}  // namespace fow
