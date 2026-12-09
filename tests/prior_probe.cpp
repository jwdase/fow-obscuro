// Small stdin/stdout bridge for actual trained-weight PyTorch/C++ parity tests.
#include <chrono>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "priors.h"
using namespace fow;

int main(int argc, char** argv) {
  try {
    init_tables();
    BoardPrior board;
    ActionPrior action;
    std::string error;
    if (argc != 3 || !board.load(argv[1], error) || !action.load(argv[2], error)) throw std::runtime_error(error);
    std::cout << std::setprecision(9);
    std::string line;
    while (std::getline(std::cin, line)) {
      std::istringstream in(line);
      std::string command, text, move;
      in >> command;
      if (command == "reset") {
        int side; in >> side; board.reset(side); std::cout << "ok\n";
      } else if (command == "observe") {
        in >> text >> move;
        const Move own = move == "-" ? NO_MOVE : parse_uci(move);
        if (move != "-" && own == NO_MOVE) throw std::runtime_error("invalid own move");
        board.observe(text, own);
        const auto query = board.query();
        std::cout << "query"; for (float value : query) std::cout << ' ' << value; std::cout << '\n';
      } else if (command == "board") {
        in >> text; std::cout << "score " << board.score(text) << '\n';
      } else if (command == "policy") {
        int side; in >> side >> text;
        MoveList moves;
        while (in >> move) { const auto m = parse_uci(move); if (!m || moves.n >= 256) throw std::runtime_error("invalid policy move"); moves.push(m); }
        const auto logits = action.logits(text, side, moves);
        std::cout << "logits"; for (float value : logits) std::cout << ' ' << value; std::cout << '\n';
      } else if (command == "sampling") {
        // Exercise deadline and duplicate-state handling using an actual native model.
        Position a; a.set_start();
        std::vector<Position> positions{a};
        for (int file = 0; file < 8; ++file) {
          Position p = a; p.side = BLACK; make_move(p, mk_move(48 + file, 40 + file)); p.side = WHITE;
          positions.push_back(p); p.castling ^= BK; positions.push_back(p);  // same board, different rights
        }
        const float before = board.score(positions[0]);
        board.anchor(positions[0]);
        if (std::abs(before - board.score(positions[0])) > 5e-4f) throw std::runtime_error("anchor changed score");
        std::vector<uint32_t> order(positions.size()); std::iota(order.begin(), order.end(), 0);
        TurnPriors priors; priors.board = &board; priors.board_pool = positions.size();
        PriorSamplingStats stats; Rng rng(17);
        priors.board_mix = 0;
        const auto saved = order;
        if (order_beliefs(positions, order, priors, rng, 1e30, stats) || order != saved || rng.s != 17)
          throw std::runtime_error("zero mixture changed uniform sampling");
        priors.board_mix = 0.25f;
        using namespace std::chrono;
        const double now = duration<double>(steady_clock::now().time_since_epoch()).count();
        if (order_beliefs(positions, order, priors, rng, now - 1, stats) != 0 || !stats.timed_out || stats.scored)
          throw std::runtime_error("deadline not respected");
        stats = {};
        if (order_beliefs(positions, order, priors, rng, now + 2, stats) != positions.size() || stats.scored != 9)
          throw std::runtime_error("board de-duplication failed");
        auto sorted = order; std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0; i < sorted.size(); ++i) if (sorted[i] != i) throw std::runtime_error("sampling dropped/duplicated states");
        const auto p = mixed_probabilities({-1000, 0, 1000}, 0.1f, 2);
        if (std::abs(std::accumulate(p.begin(), p.end(), 0.0f) - 1) > 1e-6 || p.front() < 0.29999f)
          throw std::runtime_error("mixture has no uniform floor");
        std::cout << "sampling ok\n";
      } else throw std::runtime_error("unknown command");
    }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
