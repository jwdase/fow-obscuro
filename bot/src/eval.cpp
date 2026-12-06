#include "eval.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace fow {

namespace {
double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
constexpr int MATE_CP = 100000;
}  // namespace

float cp_to_value(int cp) { return float(std::tanh(double(cp) / 600.0)); }
float mate_to_value(int mate_in) {
  if (mate_in > 0) return 1.0f - 0.002f * float(std::min(mate_in - 1, 50));
  return -1.0f + 0.002f * float(std::min(-mate_in, 50));
}

// ------------------------------------------------------------------ material
static const int PawnRankBonus[8] = {0, 0, 5, 10, 20, 35, 60, 0};

int MaterialEvaluator::static_eval(const Position& p) const {
  int score[2] = {0, 0};
  for (int c = 0; c < 2; ++c) {
    for (int pt = 0; pt < 5; ++pt) score[c] += PieceValue[pt] * popcnt(p.pcs[pt] & p.col[c]);
    Bitboard pw = p.pcs[PAWN] & p.col[c];
    while (pw) {
      int s = pop_lsb(pw);
      int r = c == WHITE ? rank_of(s) : 7 - rank_of(s);
      score[c] += PawnRankBonus[r];
    }
    Bitboard minors = (p.pcs[KNIGHT] | p.pcs[BISHOP]) & p.col[c];
    while (minors) {
      int s = pop_lsb(minors);
      int f = file_of(s), r = rank_of(s);
      score[c] += 12 - 3 * (std::abs(2 * f - 7) + std::abs(2 * r - 7)) / 2;
    }
  }
  return score[p.side] - score[p.side ^ 1];
}

int MaterialEvaluator::qsearch(const Position& p, int alpha, int beta, int depth) const {
  const int us = p.side;
  // The opponent's king may be capturable only if it moved into attack: we win.
  int ks = p.king_sq(us ^ 1);
  if (ks < 0 || attacked_by(p, ks, us)) return MATE_CP;
  int stand = static_eval(p);
  if (depth <= 0) return stand;
  if (stand >= beta) return stand;
  alpha = std::max(alpha, stand);
  MoveList ml;
  gen_moves(p, ml);
  // captures only, most valuable victim first
  std::pair<int, int> caps[256];
  int k = 0;
  for (int i = 0; i < ml.n; ++i) {
    int to = mv_to(ml.m[i]);
    if (!(p.col[us ^ 1] & sqbb(to))) continue;
    int victim = p.piece_on(to);
    int score = (victim == KING ? 10000 : PieceValue[victim]) * 16 - PieceValue[p.piece_on(mv_from(ml.m[i]))] / 16;
    caps[k++] = {score, i};
  }
  std::sort(caps, caps + k, [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
    return a.first > b.first;
  });
  for (int j = 0; j < k; ++j) {
    Position q = p;
    make_move(q, ml.m[caps[j].second]);
    if (mover_king_capturable(q)) continue;
    int v = -qsearch(q, -beta, -alpha, depth - 1);
    if (v >= beta) return v;
    alpha = std::max(alpha, v);
  }
  return alpha;
}

void MaterialEvaluator::eval_children(const Position& p, const Move* moves, int n,
                                      const uint8_t* terminal, float* out) {
  double t0 = now_s();
  for (int i = 0; i < n; ++i) {
    if (terminal[i]) continue;
    Position q = p;
    make_move(q, moves[i]);
    int v = -qsearch(q, -MATE_CP - 1, MATE_CP + 1, 6);
    out[i] = v >= MATE_CP ? 1.0f : v <= -MATE_CP ? -1.0f : cp_to_value(v);
  }
  ++calls;
  seconds += now_s() - t0;
}

// ------------------------------------------------------------------ stockfish
StockfishEvaluator::~StockfishEvaluator() {
  if (pid_ > 0) {
    send("quit");
    if (to_fd_ >= 0) close(to_fd_);
    if (from_fd_ >= 0) close(from_fd_);
    int status;
    for (int i = 0; i < 50; ++i) {
      if (waitpid(pid_, &status, WNOHANG) == pid_) return;
      usleep(2000);
    }
    kill(pid_, SIGKILL);
    waitpid(pid_, &status, 0);
  }
}

bool StockfishEvaluator::send(const std::string& s) {
  if (to_fd_ < 0) return false;
  std::string line = s + "\n";
  const char* d = line.data();
  size_t left = line.size();
  while (left) {
    ssize_t w = write(to_fd_, d, left);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    d += w;
    left -= size_t(w);
  }
  return true;
}

bool StockfishEvaluator::readline(std::string& line, double timeout_s) {
  const double deadline = now_s() + timeout_s;
  for (;;) {
    size_t nl = buf_.find('\n');
    if (nl != std::string::npos) {
      line.assign(buf_, 0, nl);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      buf_.erase(0, nl + 1);
      return true;
    }
    double left = deadline - now_s();
    if (left <= 0) return false;
    struct pollfd pfd = {from_fd_, POLLIN, 0};
    int r = poll(&pfd, 1, int(std::ceil(left * 1000)));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    char tmp[65536];
    ssize_t got = read(from_fd_, tmp, sizeof(tmp));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) return false;
    buf_.append(tmp, size_t(got));
  }
}

bool StockfishEvaluator::start(const std::string& path, int hash_mb, std::string& err) {
  int in_pipe[2], out_pipe[2];
  if (pipe(in_pipe) || pipe(out_pipe)) {
    err = "pipe failed";
    return false;
  }
  pid_ = fork();
  if (pid_ < 0) {
    err = "fork failed";
    return false;
  }
  if (pid_ == 0) {  // child: stays in our process group, so it is paused with us
    dup2(in_pipe[0], 0);
    dup2(out_pipe[1], 1);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) dup2(devnull, 2);
    close(in_pipe[0]);
    close(in_pipe[1]);
    close(out_pipe[0]);
    close(out_pipe[1]);
    execl(path.c_str(), path.c_str(), (char*)nullptr);
    _exit(127);
  }
  close(in_pipe[0]);
  close(out_pipe[1]);
  to_fd_ = in_pipe[1];
  from_fd_ = out_pipe[0];
  signal(SIGPIPE, SIG_IGN);
  std::string line;
  if (!send("uci")) {
    err = "cannot write to engine";
    return false;
  }
  bool uciok = false;
  while (readline(line, 10.0))
    if (line == "uciok") {
      uciok = true;
      break;
    }
  if (!uciok) {
    err = "no uciok from " + path;
    return false;
  }
  send("setoption name Threads value 1");
  send("setoption name Hash value " + std::to_string(hash_mb));
  send("setoption name MultiPV value 256");
  send("ucinewgame");
  send("isready");
  bool ready = false;
  while (readline(line, 20.0))
    if (line == "readyok") {
      ready = true;
      break;
    }
  if (!ready) {
    err = "no readyok";
    return false;
  }
  ok_ = true;
  return true;
}

bool StockfishEvaluator::search(const std::string& fen, std::unordered_map<std::string, float>& scores,
                                float& best) {
  scores.clear();
  best = -2.0f;
  if (!send("position fen " + fen) || !send("go depth 1")) return false;
  std::string line;
  for (;;) {
    if (!readline(line, 5.0)) return false;
    if (line.compare(0, 8, "bestmove") == 0) break;
    if (line.compare(0, 10, "info depth") != 0) continue;
    // info depth D ... multipv K score (cp X | mate Y) [bound] ... pv MOVE ...
    std::istringstream ss(line);
    std::string tok, mv;
    bool have = false;
    float val = 0;
    while (ss >> tok) {
      if (tok == "score") {
        std::string kind;
        int x;
        ss >> kind >> x;
        if (kind == "cp") {
          val = cp_to_value(x);  // exactly 0 for a draw score; see the stalemate check
          have = true;
        } else if (kind == "mate") {
          val = x == 0 ? -1.0f : mate_to_value(x);
          have = true;
        }
      } else if (tok == "pv") {
        ss >> mv;
        break;
      }
    }
    if (have && !mv.empty()) {
      scores[mv] = val;
      best = std::max(best, val);
    }
  }
  return true;
}

void StockfishEvaluator::eval_children(const Position& p, const Move* moves, int n,
                                       const uint8_t* terminal, float* out) {
  if (!ok_) {
    fallback_.eval_children(p, moves, n, terminal, out);
    return;
  }
  double t0 = now_s();
  float best;
  if (!search(to_fen(p), scores_, best)) {
    ok_ = false;  // engine died or hung: degrade to the material evaluator for good
    fallback_.eval_children(p, moves, n, terminal, out);
    return;
  }
  std::unordered_map<std::string, float> child_scores;
  for (int i = 0; i < n; ++i) {
    if (terminal[i]) continue;
    auto it = scores_.find(move_uci(moves[i]));
    Position q = p;
    make_move(q, moves[i]);
    if (it != scores_.end()) {
      out[i] = it->second;
      // Stockfish scores stalemate 0, but in FoW the stalemated side must expose its king.
      if (it->second == 0.0f && !has_safe_move(q)) out[i] = 1.0f;
      continue;
    }
    // A FoW-only move (castling out of or through attack): evaluate the child itself.
    float child_best;
    if (search(to_fen(q), child_scores, child_best))
      out[i] = child_scores.empty() ? 1.0f : -child_best;
    else
      out[i] = 0.0f;
  }
  ++calls;
  seconds += now_s() - t0;
}

}  // namespace fow
