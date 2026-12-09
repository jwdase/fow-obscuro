#include "priors.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>

namespace fow {
namespace {
constexpr int H = 96, G = 3 * H, B = 128, A = 256;
constexpr const char* VOCAB = "-PNBRQKpnbrqk?";
double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
struct Tensor { std::vector<uint32_t> shape; std::vector<float> values; };
using Tensors = std::map<std::string, Tensor>;

uint32_t crc32(const unsigned char* p, size_t n) {
  uint32_t crc = ~0u;
  while (n--) {
    crc ^= *p++;
    for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1)));
  }
  return ~crc;
}
Tensors read_model(const std::string& path, uint32_t kind) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("cannot open " + path);
  const auto length = input.tellg();
  if (length < 20 || length > 64 * 1024 * 1024) throw std::runtime_error("invalid model size");
  std::vector<unsigned char> bytes(static_cast<size_t>(length));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), length)) throw std::runtime_error("truncated model");
  size_t offset = 8;
  auto word = [&]() {
    if (offset + 4 > bytes.size()) throw std::runtime_error("truncated model metadata");
    uint32_t value = 0;
    for (int k = 0; k < 4; ++k) value |= uint32_t(bytes[offset++]) << (8 * k);
    return value;
  };
  if (std::memcmp(bytes.data(), "FOWPR001", 8) || word() != kind) throw std::runtime_error("wrong model type/version");
  const uint32_t count = word();
  if (count > 64) throw std::runtime_error("too many tensors");
  Tensors result;
  for (uint32_t k = 0; k < count; ++k) {
    const uint32_t size = word();
    if (!size || size > 128 || offset + size > bytes.size()) throw std::runtime_error("invalid tensor name");
    std::string name(reinterpret_cast<char*>(bytes.data() + offset), size);
    offset += size;
    Tensor tensor;
    const uint32_t dimensions = word();
    if (!dimensions || dimensions > 3) throw std::runtime_error("invalid tensor dimensions");
    size_t elements = 1;
    for (uint32_t d = 0; d < dimensions; ++d) {
      const uint32_t extent = word();
      if (!extent || extent > 20000 || elements > 2000000 / extent) throw std::runtime_error("tensor too large");
      elements *= extent;
      tensor.shape.push_back(extent);
    }
    tensor.values.resize(elements);
    for (float& value : tensor.values) {
      const uint32_t bits = word();
      static_assert(sizeof(float) == sizeof(bits));
      std::memcpy(&value, &bits, 4);
      if (!std::isfinite(value) || std::abs(value) > 1e6f) throw std::runtime_error("invalid model weight");
    }
    if (!result.emplace(name, std::move(tensor)).second) throw std::runtime_error("duplicate tensor");
  }
  if (offset + 4 != bytes.size()) throw std::runtime_error("unexpected model payload");
  const uint32_t actual = crc32(bytes.data(), offset);
  if (word() != actual) throw std::runtime_error("model checksum mismatch");
  return result;
}
std::span<const float> get(const Tensors& ts, const std::string& name, std::initializer_list<uint32_t> shape) {
  auto found = ts.find(name);
  if (found == ts.end() || found->second.shape != std::vector<uint32_t>(shape))
    throw std::runtime_error("wrong/missing tensor: " + name);
  return {found->second.values.data(), found->second.values.size()};
}
int token(char c, bool observation = false) {
  const char* p = std::strchr(VOCAB, c);
  if (!p || !c || (!observation && c == '?')) throw std::runtime_error("invalid board token");
  return int(p - VOCAB);
}
std::array<int, 64> tokens(const std::string& board, bool observation = false) {
  if (board.size() != 64) throw std::runtime_error("board must have 64 squares");
  std::array<int, 64> out{};
  for (int i = 0; i < 64; ++i) out[i] = token(board[i], observation);
  return out;
}
// Four accumulators keep the small dense layers efficient without fast-math.
float dot(const float* a, const float* b, int n) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int k = 0;
  for (; k + 3 < n; k += 4) { s0 += a[k] * b[k]; s1 += a[k+1] * b[k+1]; s2 += a[k+2] * b[k+2]; s3 += a[k+3] * b[k+3]; }
  float sum = (s0 + s1) + (s2 + s3);
  for (; k < n; ++k) sum += a[k] * b[k];
  return sum;
}
void linear(std::span<const float> w, std::span<const float> b, const float* x, float* y, int ni, int no) {
  for (int j = 0; j < no; ++j) y[j] = b[j] + dot(w.data() + j * ni, x, ni);
}
// Fold an embedding followed by a linear layer into a lookup table.
std::vector<float> fold(std::span<const float> w, int inputs, int outputs, int offset,
                        std::span<const float> embedding, int vocabulary, int width) {
  std::vector<float> out(vocabulary * outputs, 0);
  for (int t = 0; t < vocabulary; ++t)
    for (int j = 0; j < outputs; ++j)
      out[t * outputs + j] = dot(w.data() + j * inputs + offset, embedding.data() + t * width, width);
  return out;
}
void add(float* destination, const float* source, int n) { for (int j = 0; j < n; ++j) destination[j] += source[j]; }
float sigmoid(float x) { return x >= 0 ? 1 / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x)); }
std::array<int, 65536> action_ids() {
  std::array<int, 65536> ids;
  ids.fill(-1);
  int index = 0;
  for (int a = 0; a < 64; ++a) for (int b = 0; b < 64; ++b) if (a != b) ids[mk_move(a, b)] = index++;
  for (int a = 0; a < 64; ++a) for (int b = 0; b < 64; ++b)
    if (((a / 8 == 6 && b / 8 == 7) || (a / 8 == 1 && b / 8 == 0)) && std::abs(a % 8 - b % 8) <= 1)
      for (int promo : {QUEEN, ROOK, BISHOP, KNIGHT}) ids[mk_move(a, b, promo)] = index++;
  if (index != 4208) throw std::runtime_error("action vocabulary error");
  return ids;
}
}  // namespace

struct BoardPrior::Impl {
  Tensors ts;
  std::vector<float> observation, source, destination, promotion, side, board_terms;
  std::array<float, H> state{}, q{};
  std::array<float, B> empty_base{}, anchor_base{};
  std::array<int, 64> anchor_tokens{};
  int color = 0, steps = 0;
  void prepare() {
    const auto& w = get(ts, "history_encoder.weight_ih_l0", {G, 544});
    const auto& obs = get(ts, "observation_embedding.weight", {14, 8});
    observation.resize(64 * 14 * G);
    for (int s = 0; s < 64; ++s) {
      auto f = fold(w, 544, G, s * 8, obs, 14, 8);
      std::copy(f.begin(), f.end(), observation.begin() + s * 14 * G);
    }
    const auto& squares = get(ts, "square_embedding.weight", {65, 8});
    source = fold(w, 544, G, 512, squares, 65, 8);
    destination = fold(w, 544, G, 520, squares, 65, 8);
    promotion = fold(w, 544, G, 528, get(ts, "promotion_embedding.weight", {5, 8}), 5, 8);
    side = fold(w, 544, G, 536, get(ts, "side_embedding.weight", {2, 8}), 2, 8);
    get(ts, "history_encoder.weight_hh_l0", {G, H});
    get(ts, "history_encoder.bias_ih_l0", {G}); get(ts, "history_encoder.bias_hh_l0", {G});
    get(ts, "query.weight", {H, H}); get(ts, "query.bias", {H});
    get(ts, "board_encoder.2.weight", {H, B}); get(ts, "board_encoder.2.bias", {H});
    get(ts, "board_bias.weight", {1, H}); get(ts, "board_bias.bias", {1});
    const auto& bw = get(ts, "board_encoder.0.weight", {B, 512});
    const auto& be = get(ts, "board_embedding.weight", {13, 8});
    const auto& bb = get(ts, "board_encoder.0.bias", {B});
    std::copy(bb.begin(), bb.end(), empty_base.begin());
    board_terms.resize(64 * 13 * B);
    for (int s = 0; s < 64; ++s) {
      auto f = fold(bw, 512, B, s * 8, be, 13, 8);
      add(empty_base.data(), f.data(), B);
      for (int t = 0; t < 13; ++t) for (int j = 0; j < B; ++j)
        board_terms[(s * 13 + t) * B + j] = f[t * B + j] - f[j];
    }
    if (ts.size() != 17) throw std::runtime_error("unexpected board tensors");
    anchor_base = empty_base;
  }
  float score(const std::array<int, 64>& board) const {
    if (!steps) throw std::runtime_error("board prior needs an observation");
    std::array<float, B> first = anchor_base;
    for (int s = 0; s < 64; ++s) if (board[s] != anchor_tokens[s]) {
      const float* a = board_terms.data() + (s * 13 + board[s]) * B;
      const float* b = board_terms.data() + (s * 13 + anchor_tokens[s]) * B;
      for (int j = 0; j < B; ++j) first[j] += a[j] - b[j];
    }
    for (float& value : first) value = std::max(0.0f, value);
    std::array<float, H> encoded;
    linear(get(ts, "board_encoder.2.weight", {H, B}), get(ts, "board_encoder.2.bias", {H}), first.data(), encoded.data(), B, H);
    for (float& value : encoded) value = std::tanh(value);
    const float score = dot(encoded.data(), q.data(), H) / std::sqrt(float(H))
        + dot(get(ts, "board_bias.weight", {1, H}).data(), encoded.data(), H)
        + get(ts, "board_bias.bias", {1})[0];
    if (!std::isfinite(score)) throw std::runtime_error("non-finite board score");
    return score;
  }
};

BoardPrior::BoardPrior() = default;
BoardPrior::~BoardPrior() = default;
bool BoardPrior::load(const std::string& path, std::string& error) {
  try {
    auto p = std::make_unique<Impl>();
    p->ts = read_model(path, 1);
    p->prepare();
    impl_ = std::move(p);
    reset(WHITE);
    return true;
  } catch (const std::exception& e) { error = e.what(); return false; }
}
void BoardPrior::reset(int side) {
  if (!impl_ || (side != WHITE && side != BLACK)) throw std::runtime_error("invalid board prior state/side");
  impl_->color = side; impl_->steps = 0; impl_->state.fill(0); impl_->q.fill(0);
  impl_->anchor_tokens.fill(0); impl_->anchor_base = impl_->empty_base;
}
void BoardPrior::observe(const std::string& observation, Move move) {
  if (!impl_) throw std::runtime_error("board prior not loaded");
  auto& p = *impl_;
  const auto obs = tokens(observation, true);
  const auto& b = get(p.ts, "history_encoder.bias_ih_l0", {G});
  std::array<float, G> input, recurrent;
  std::copy(b.begin(), b.end(), input.begin());
  for (int s = 0; s < 64; ++s) add(input.data(), p.observation.data() + (s * 14 + obs[s]) * G, G);
  add(input.data(), p.source.data() + (move ? mv_from(move) + 1 : 0) * G, G);
  add(input.data(), p.destination.data() + (move ? mv_to(move) + 1 : 0) * G, G);
  if (mv_promo(move) > QUEEN) throw std::runtime_error("invalid previous move promotion");
  add(input.data(), p.promotion.data() + mv_promo(move) * G, G);
  add(input.data(), p.side.data() + p.color * G, G);
  linear(get(p.ts, "history_encoder.weight_hh_l0", {G, H}), get(p.ts, "history_encoder.bias_hh_l0", {G}),
         p.state.data(), recurrent.data(), H, G);
  for (int j = 0; j < H; ++j) {
    const float r = sigmoid(input[j] + recurrent[j]);
    const float z = sigmoid(input[H+j] + recurrent[H+j]);
    const float n = std::tanh(input[2*H+j] + r * recurrent[2*H+j]);
    p.state[j] = (1 - z) * n + z * p.state[j];
  }
  linear(get(p.ts, "query.weight", {H, H}), get(p.ts, "query.bias", {H}), p.state.data(), p.q.data(), H, H);
  for (float value : p.q) if (!std::isfinite(value)) throw std::runtime_error("non-finite history state");
  ++p.steps;
}
void BoardPrior::anchor(const Position& position) {
  if (!impl_) throw std::runtime_error("board prior not loaded");
  auto& p = *impl_;
  p.anchor_tokens = tokens(board_string(position));
  p.anchor_base = p.empty_base;
  for (int s = 0; s < 64; ++s) add(p.anchor_base.data(), p.board_terms.data() + (s * 13 + p.anchor_tokens[s]) * B, B);
}
float BoardPrior::score(const Position& position) const { return score(board_string(position)); }
float BoardPrior::score(const std::string& board) const {
  if (!impl_) throw std::runtime_error("board prior not loaded");
  return impl_->score(tokens(board));
}
std::array<float, H> BoardPrior::query() const {
  if (!impl_) throw std::runtime_error("board prior not loaded");
  return impl_->q;
}

struct ActionPrior::Impl {
  Tensors ts;
  std::vector<float> observation, side;
  std::array<int, 65536> ids;
  void prepare() {
    const auto& w = get(ts, "network.0.weight", {A, 1040});
    const auto& e = get(ts, "observation_embedding.weight", {14, 16});
    observation.resize(64 * 14 * A);
    for (int s = 0; s < 64; ++s) {
      auto f = fold(w, 1040, A, s * 16, e, 14, 16);
      std::copy(f.begin(), f.end(), observation.begin() + s * 14 * A);
    }
    side = fold(w, 1040, A, 1024, get(ts, "side_embedding.weight", {2, 16}), 2, 16);
    get(ts, "network.0.bias", {A}); get(ts, "network.3.weight", {A, A}); get(ts, "network.3.bias", {A});
    get(ts, "network.6.weight", {4208, A}); get(ts, "network.6.bias", {4208});
    if (ts.size() != 8) throw std::runtime_error("unexpected action tensors");
    ids = action_ids();
  }
};
ActionPrior::ActionPrior() = default;
ActionPrior::~ActionPrior() = default;
bool ActionPrior::load(const std::string& path, std::string& error) {
  try {
    auto p = std::make_unique<Impl>(); p->ts = read_model(path, 2); p->prepare(); impl_ = std::move(p); return true;
  } catch (const std::exception& e) { error = e.what(); return false; }
}
std::vector<float> ActionPrior::logits(const std::string& observation, int side, const MoveList& moves) const {
  if (!impl_ || (side != WHITE && side != BLACK)) throw std::runtime_error("invalid action prior state/side");
  const auto& p = *impl_;
  const auto obs = tokens(observation, true);
  std::array<float, A> first, second;
  const auto& bias = get(p.ts, "network.0.bias", {A});
  std::copy(bias.begin(), bias.end(), first.begin());
  for (int s = 0; s < 64; ++s) add(first.data(), p.observation.data() + (s * 14 + obs[s]) * A, A);
  add(first.data(), p.side.data() + side * A, A);
  for (float& value : first) value = std::max(0.0f, value);
  linear(get(p.ts, "network.3.weight", {A, A}), get(p.ts, "network.3.bias", {A}), first.data(), second.data(), A, A);
  for (float& value : second) value = std::max(0.0f, value);
  const auto& w = get(p.ts, "network.6.weight", {4208, A});
  const auto& b = get(p.ts, "network.6.bias", {4208});
  std::vector<float> result;
  for (int i = 0; i < moves.n; ++i) {
    const int id = p.ids[moves.m[i]];
    if (id < 0) throw std::runtime_error("move outside action vocabulary");
    const float value = b[id] + dot(w.data() + id * A, second.data(), A);
    if (!std::isfinite(value)) throw std::runtime_error("non-finite policy score");
    result.push_back(value);
  }
  return result;
}

std::vector<float> mixed_probabilities(const std::vector<float>& logits, float mixture, float temperature) {
  if (logits.empty()) return {};
  if (!std::isfinite(mixture) || mixture < 0 || mixture > 1 || !std::isfinite(temperature) || temperature <= 0)
    throw std::runtime_error("invalid prior mixture/temperature");
  for (float v : logits) if (!std::isfinite(v)) throw std::runtime_error("non-finite prior logit");
  const float maximum = *std::max_element(logits.begin(), logits.end());
  std::vector<float> result;
  double sum = 0;
  for (float value : logits) { result.push_back(std::exp((value - maximum) / temperature)); sum += result.back(); }
  for (float& value : result) value = float((1 - mixture) / result.size() + mixture * value / sum);
  return result;
}

size_t order_beliefs(const std::vector<Position>& positions, std::vector<uint32_t>& order,
                    const TurnPriors& priors, Rng& rng, double deadline, PriorSamplingStats& stats) {
  if (!priors.board || priors.board_mix <= 0 || order.size() < 2) return 0;
  const double started = now_s();
  const size_t limit = std::min(order.size(), priors.board_pool);
  struct Group { float score; size_t count; };
  std::vector<Group> groups;
  std::unordered_map<std::string, size_t> by_board;
  std::vector<size_t> membership;
  try {
    for (size_t i = 0; i < limit; ++i) {
      if (now_s() >= deadline) { stats.timed_out = true; break; }
      std::swap(order[i], order[i + rng.below(order.size() - i)]);
      const std::string board = board_string(positions[order[i]]);
      auto found = by_board.find(board);
      size_t group;
      if (found == by_board.end()) {
        group = groups.size();
        groups.push_back({priors.board->score(board), 0});
        by_board.emplace(board, group);
        ++stats.scored;
      } else group = found->second;
      ++groups[group].count;
      membership.push_back(group);
    }
    if (membership.size() >= 2) {
      std::vector<float> scores;
      for (const auto& group : groups) scores.push_back(group.score);
      const auto probabilities = mixed_probabilities(scores, 1.0f, priors.board_temperature);
      std::vector<std::pair<double, uint32_t>> race;
      for (size_t i = 0; i < membership.size(); ++i) {
        const size_t group = membership[i];
        const double weight = (1 - priors.board_mix) / membership.size()
            + priors.board_mix * probabilities[group] / groups[group].count;
        race.emplace_back(-std::log(std::max(rng.uniform(), 1e-15)) / weight, order[i]);
      }
      std::sort(race.begin(), race.end());
      for (size_t i = 0; i < race.size(); ++i) order[i] = race[i].second;
    }
  } catch (const std::exception&) { stats.failed = true; }
  stats.seconds = now_s() - started;
  return stats.failed ? 0 : membership.size();
}
}  // namespace fow
