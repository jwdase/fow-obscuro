// Offline bridge to the production tracker. Hidden boards and opponent moves
// are deliberately absent from this input protocol.
// argv: white|black belief_cap seed [--audit-labels file]
// stdin per observation: <64 chars> <previous own move or -> <emit 0|1>
// stdout: one JSON object per input line. emit=0 avoids serializing candidates.
// Audit mode additionally permits emit=2 (count without emitting boards).
// Labels are read by the audit observer AFTER the tracker update, never passed
// to Belief, used to filter candidates, or used to draw random samples.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/resource.h>

#include "belief.h"

int main(int argc, char** argv) {
  using namespace fow;
  try {
    if ((argc != 4 && argc != 6) ||
        (std::string(argv[1]) != "white" && std::string(argv[1]) != "black"))
      throw std::runtime_error("usage: belief_candidates white|black cap seed [--audit-labels file]");
    std::ifstream labels;
    if (argc == 6) {
      if (std::string(argv[4]) != "--audit-labels") throw std::runtime_error("unknown audit option");
      labels.open(argv[5]);
      if (!labels) throw std::runtime_error("cannot read audit labels");
    }
    const int us = std::string(argv[1]) == "white" ? WHITE : BLACK;
    const size_t cap = std::stoull(argv[2]);
    if (cap < 512 || cap > 60000) throw std::runtime_error("cap must be in [512, 60000]");
    init_tables();
    Belief belief;
    belief.reset(us);
    belief.cap = cap;
    Rng rng(std::stoull(argv[3]));
    std::string observation, previous;
    int emit, ply = 0;
    while (std::cin >> observation >> previous >> emit) {
      if (emit < 0 || emit > 2 || (emit == 2 && argc != 6))
        throw std::runtime_error("invalid emission mode");
      Obs obs;
      if (!parse_obs(observation, obs)) throw std::runtime_error("invalid observation");
      BeliefStats stats;
      if (ply == 0) {
        if (previous != "-" || !consistent(belief.P.front(), us, obs))
          throw std::runtime_error("expected the standard starting observation");
      } else if ((ply - 1) % 2 == us) {
        const Move move = parse_uci(previous);
        if (move == NO_MOVE) throw std::runtime_error("own move is missing");
        stats = belief.after_own_move(move, obs, rng);
      } else {
        if (previous != "-") throw std::runtime_error("opponent move must not be supplied");
        stats = belief.after_opp_move(obs, rng);
      }
      const auto summary_start = std::chrono::steady_clock::now();
      std::string truth;
      bool present = false;
      if (argc == 6 && (!(labels >> truth) || truth.size() != 64 ||
                       truth.find_first_not_of("-PNBRQKpnbrqk") != std::string::npos))
        throw std::runtime_error("invalid or missing audit label");
      std::set<std::string> boards;
      if (emit || argc == 6) for (const Position& p : belief.P) {
        if (emit && !consistent(p, us, obs)) throw std::runtime_error("inconsistent tracker candidate");
        const std::string board = board_string(p);
        if (argc == 6 && board == truth) present = true;
        if (emit) boards.insert(board);  // merge castling/en-passant variants
      }
      const double summary_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - summary_start).count();
      struct rusage usage{};
      getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
      const uint64_t rss_bytes = uint64_t(usage.ru_maxrss);
#else
      const uint64_t rss_bytes = uint64_t(usage.ru_maxrss) * 1024;
#endif
      std::cout << std::setprecision(10);
      std::cout << "{\"ply\":" << ply++ << ",\"positions\":" << belief.P.size()
                << ",\"approximate\":" << (belief.approximate ? "true" : "false")
                << ",\"recovered\":" << (stats.recovered ? "true" : "false")
                << ",\"capped\":" << (stats.capped ? "true" : "false")
                << ",\"generated\":" << stats.generated
                << ",\"update_seconds\":" << stats.seconds
                << ",\"summary_seconds\":" << summary_seconds
                << ",\"peak_rss_bytes\":" << rss_bytes
                << ",\"candidate_boards\":" << boards.size();
      if (argc == 6) std::cout << ",\"audit_present\":" << (present ? "true" : "false");
      std::cout << ",\"boards\":[";
      bool first = true;
      if (emit == 1) for (const auto& board : boards) {
        if (!first) std::cout << ',';
        std::cout << '"' << board << '"';
        first = false;
      }
      std::cout << "]}\n";
    }
    if (!std::cin.eof()) throw std::runtime_error("malformed protocol input");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
