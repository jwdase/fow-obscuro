// The set P of positions consistent with every observation seen so far.
#pragma once

#include <cstdint>
#include <vector>

#include "chess.h"

namespace fow {

struct Rng {  // splitmix64
  uint64_t s;
  explicit Rng(uint64_t seed = 1) : s(seed) {}
  uint64_t next() {
    s += 0x9e3779b97f4a7c15ULL;
    return mix64(s);
  }
  double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
  uint64_t below(uint64_t n) { return n ? next() % n : 0; }
};

// Open-addressing set of 64-bit hashes (0 is reserved as "empty").
class HashSet {
 public:
  void reset(size_t expected);
  bool insert(uint64_t h);  // true if newly inserted
  bool contains(uint64_t h) const;
  size_t size() const { return count_; }

 private:
  std::vector<uint64_t> table_;
  size_t mask_ = 0, count_ = 0;
};

struct BeliefStats {
  size_t before = 0, generated = 0, after = 0;
  bool capped = false, recovered = false;
  double seconds = 0;
};

class Belief {
 public:
  int us = WHITE;
  std::vector<Position> P;
  size_t cap = 60000;        // larger sets are subsampled uniformly (then approximate)
  bool approximate = false;  // true once P may have lost the true position
  int opp_count[6] = {8, 2, 2, 2, 1, 1};  // opponent material believed on the board

  void reset(int color);  // P = {initial position}
  // We played m; o is our observation after it (opponent to move).
  BeliefStats after_own_move(Move m, const Obs& o, Rng& rng);
  // The opponent moved; o is our observation (we are to move).
  BeliefStats after_opp_move(const Obs& o, Rng& rng);
  // Rebuild hypotheses from the current observation alone (P became empty).
  size_t recover(const Obs& o, int side_to_move, uint8_t our_castling, Rng& rng, size_t want,
                 int max_tries);

 private:
  void subsample(Rng& rng);
  HashSet seen_;
  uint8_t our_castling_ = 0;
};

}  // namespace fow
