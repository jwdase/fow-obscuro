// Optional, dependency-free inference for the frozen offline priors.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "belief.h"

namespace fow {

class BoardPrior {
 public:
  BoardPrior();
  ~BoardPrior();
  bool load(const std::string& path, std::string& error);
  void reset(int side);
  // One step for EVERY observation, including observations on the opponent's turn.
  // previous_own_move is nonzero only when we made the preceding move.
  void observe(const std::string& observation, Move previous_own_move);
  void anchor(const Position& position);  // acceleration only; does not change scores
  float score(const Position& position) const;
  float score(const std::string& board) const;
  std::array<float, 96> query() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class ActionPrior {
 public:
  ActionPrior();
  ~ActionPrior();
  bool load(const std::string& path, std::string& error);
  std::vector<float> logits(const std::string& observation, int side, const MoveList& moves) const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct TurnPriors {
  const BoardPrior* board = nullptr;
  float board_mix = 0.25f, board_temperature = 1.0f;
  size_t board_pool = 1024;
  double budget_fraction = 0.1;
  // Multipliers of the root PUCT exploration bonus; immutable during search.
  std::unordered_map<Move, float> action_factors;
};

struct PriorSamplingStats {
  size_t scored = 0;
  double seconds = 0;
  bool timed_out = false, failed = false;
};

std::vector<float> mixed_probabilities(const std::vector<float>& logits, float mixture, float temperature);
// Prioritize a uniformly proposed pool without removing anything from belief P.
// Returns the length of the already shuffled/prioritized prefix in order.
size_t order_beliefs(const std::vector<Position>& positions, std::vector<uint32_t>& order,
                    const TurnPriors& priors, Rng& rng, double deadline, PriorSamplingStats& stats);

}  // namespace fow
