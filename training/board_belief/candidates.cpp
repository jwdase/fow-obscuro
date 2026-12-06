// Offline bridge to the production tracker. Hidden boards and opponent moves
// are deliberately absent from this input protocol.
// argv: white|black belief_cap seed
// stdin per observation: <64 chars> <previous own move or -> <emit 0|1>
// stdout: one JSON object per input line. emit=0 avoids serializing candidates.
#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

#include "belief.h"

int main(int argc, char** argv) {
  using namespace fow;
  try {
    if (argc != 4 || (std::string(argv[1]) != "white" && std::string(argv[1]) != "black"))
      throw std::runtime_error("usage: belief_candidates white|black cap seed");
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
      std::set<std::string> boards;
      if (emit) for (const Position& p : belief.P) {
        if (!consistent(p, us, obs)) throw std::runtime_error("inconsistent tracker candidate");
        boards.insert(board_string(p));  // predict placements, merging rights/ep variants
      }
      std::cout << "{\"ply\":" << ply++ << ",\"positions\":" << belief.P.size()
                << ",\"approximate\":" << (belief.approximate ? "true" : "false")
                << ",\"recovered\":" << (stats.recovered ? "true" : "false")
                << ",\"boards\":[";
      bool first = true;
      for (const auto& board : boards) {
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
