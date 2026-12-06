// Leaf evaluators. Values are in [-1, 1] from the perspective of the player who
// moves at the expanded node (the "mover").
#pragma once

#include <sys/types.h>

#include <string>
#include <unordered_map>

#include "chess.h"

namespace fow {

// tanh(cp / 600), the mapping used by Zhang & Sandholm (2021), whose clamping the
// Obscuro paper reuses for its Stockfish leaf values.
float cp_to_value(int cp);
float mate_to_value(int mate_in);  // >0: the side to move mates

class Evaluator {
 public:
  virtual ~Evaluator() = default;
  // out[i] = value of the child reached by moves[i] (terminal[i] entries are skipped).
  virtual void eval_children(const Position& p, const Move* moves, int n, const uint8_t* terminal,
                             float* out) = 0;
  virtual const char* name() const = 0;
  uint64_t calls = 0;
  double seconds = 0;
};

// Material + small positional terms with a capture-only quiescence search.
class MaterialEvaluator : public Evaluator {
 public:
  void eval_children(const Position& p, const Move* moves, int n, const uint8_t* terminal,
                     float* out) override;
  const char* name() const override { return "material-qsearch"; }
  int static_eval(const Position& p) const;  // centipawns for the side to move
  int qsearch(const Position& p, int alpha, int beta, int depth) const;
};

// Stockfish over UCI: one `go depth 1` call in MultiPV mode per expansion returns
// the depth-1 score of every child (paper, Appendix C.5).
class StockfishEvaluator : public Evaluator {
 public:
  ~StockfishEvaluator() override;
  bool start(const std::string& path, int hash_mb, std::string& err);
  void eval_children(const Position& p, const Move* moves, int n, const uint8_t* terminal,
                     float* out) override;
  const char* name() const override { return ok_ ? "stockfish-d1-multipv" : "material-fallback"; }
  bool ok() const { return ok_; }
  pid_t pid() const { return pid_; }

 private:
  bool send(const std::string& s);
  bool readline(std::string& line, double timeout_s);
  // Runs `go depth 1` on fen; fills uci -> score (mover-perspective value). Returns false on error.
  bool search(const std::string& fen, std::unordered_map<std::string, float>& scores, float& best);
  pid_t pid_ = -1;
  int to_fd_ = -1, from_fd_ = -1;
  std::string buf_;
  bool ok_ = false;
  MaterialEvaluator fallback_;
  std::unordered_map<std::string, float> scores_;
};

}  // namespace fow
