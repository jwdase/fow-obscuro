#include "belief.h"

#include <algorithm>
#include <chrono>

namespace fow {

namespace {
double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

void HashSet::reset(size_t expected) {
  size_t cap = 16;
  while (cap < expected * 2 + 16) cap <<= 1;
  table_.assign(cap, 0);
  mask_ = cap - 1;
  count_ = 0;
}

bool HashSet::insert(uint64_t h) {
  if (h == 0) h = 1;
  if ((count_ + 1) * 2 > table_.size()) {  // grow
    std::vector<uint64_t> old;
    old.swap(table_);
    table_.assign(old.size() * 2, 0);
    mask_ = table_.size() - 1;
    count_ = 0;
    for (uint64_t x : old)
      if (x) insert(x);
  }
  size_t i = h & mask_;
  while (table_[i]) {
    if (table_[i] == h) return false;
    i = (i + 1) & mask_;
  }
  table_[i] = h;
  ++count_;
  return true;
}

bool HashSet::contains(uint64_t h) const {
  if (h == 0) h = 1;
  if (table_.empty()) return false;
  size_t i = h & mask_;
  while (table_[i]) {
    if (table_[i] == h) return true;
    i = (i + 1) & mask_;
  }
  return false;
}

void Belief::reset(int color) {
  us = color;
  P.clear();
  Position s;
  s.set_start();
  P.push_back(s);
  approximate = false;
  static const int start_counts[6] = {8, 2, 2, 2, 1, 1};
  std::copy(start_counts, start_counts + 6, opp_count);
  our_castling_ = color == WHITE ? (WK | WQ) : (BK | BQ);
}

void Belief::subsample(Rng& rng) {
  if (P.size() <= cap) return;
  for (size_t i = 0; i < cap; ++i) std::swap(P[i], P[i + rng.below(P.size() - i)]);
  P.resize(cap);
  approximate = true;
}

BeliefStats Belief::after_own_move(Move m, const Obs& o, Rng& rng) {
  BeliefStats st;
  double t0 = now_s();
  st.before = P.size();
  const int them = us ^ 1;
  if (!P.empty()) {  // material bookkeeping: a capture is visible to us before we make it
    const Position& p = P.front();
    int to = mv_to(m);
    if (p.col[them] & sqbb(to)) {
      int pt = p.piece_on(to);
      if (pt != NO_PIECE && opp_count[pt] > 0) --opp_count[pt];
    } else if (p.piece_on(mv_from(m)) == PAWN && to == p.ep && file_of(mv_from(m)) != file_of(to)) {
      if (opp_count[PAWN] > 0) --opp_count[PAWN];
    }
  }
  std::vector<Position> next;
  next.reserve(P.size());
  seen_.reset(P.size());
  MoveList ml;
  for (const Position& s : P) {
    gen_moves(s, ml);
    if (!ml.contains(m)) continue;  // only possible for approximate (recovered) sets
    Position t = s;
    make_move(t, m);
    ++st.generated;
    if (mover_king_capturable(t)) continue;  // the game would have ended
    if (!consistent(t, us, o)) continue;
    MoveList reply;
    gen_moves(t, reply);
    if (reply.n == 0) continue;  // opponent would have lost on the spot
    if (seen_.insert(pos_hash(t))) next.push_back(t);
  }
  P.swap(next);
  if (P.size() > cap) {
    subsample(rng);
    st.capped = true;
  }
  // Our own rights follow from our own moves alone (python-chess push rule).
  {
    const int from = mv_from(m), to = mv_to(m);
    auto corner = [](int s) -> uint8_t {
      return s == 0 ? WQ : s == 7 ? WK : s == 56 ? BQ : s == 63 ? BK : 0;
    };
    our_castling_ &= uint8_t(~(corner(from) | corner(to)));
    const int home = us == WHITE ? 4 : 60;
    if (from == home && (o.pcs[KING] & o.col[us] & sqbb(to))) our_castling_ = 0;
  }
  if (P.empty()) {
    recover(o, them, our_castling_, rng, 512, 40000);
    st.recovered = true;
    approximate = true;
  }
  st.after = P.size();
  st.seconds = now_s() - t0;
  return st;
}

BeliefStats Belief::after_opp_move(const Obs& o, Rng& rng) {
  BeliefStats st;
  double t0 = now_s();
  st.before = P.size();
  std::vector<Position> next;
  next.reserve(std::min<size_t>(P.size() * 4 + 16, cap * 2));
  seen_.reset(std::min<size_t>(P.size() * 4 + 16, cap * 2));
  MoveList ml;
  for (const Position& s : P) {
    gen_moves(s, ml);
    for (int i = 0; i < ml.n; ++i) {
      const Move m = ml.m[i];
      const int to = mv_to(m);
      // Cheap pre-filter: afterwards our pieces must be exactly the ones we see. A
      // normal move can only remove our piece on `to`; en passant removes a pawn
      // elsewhere, so it skips the pre-filter and is checked after make_move.
      const bool ep_capture =
          to == s.ep && file_of(mv_from(m)) != file_of(to) && (s.pcs[PAWN] & sqbb(mv_from(m)));
      if (!ep_capture && (s.col[us] & ~sqbb(to)) != o.col[us]) continue;
      Position t = s;
      make_move(t, m);
      ++st.generated;
      if (t.col[us] != o.col[us]) continue;
      if (mover_king_capturable(t)) continue;  // the game would have ended
      if (!consistent(t, us, o)) continue;
      if (seen_.insert(pos_hash(t))) next.push_back(t);
    }
  }
  P.swap(next);
  if (P.size() > cap) {
    subsample(rng);
    st.capped = true;
  }
  {  // a rook captured on its corner loses its right
    const int r = us == WHITE ? 0 : 56;
    const Bitboard rooks = o.pcs[ROOK] & o.col[us];
    if (!(rooks & sqbb(r + 7))) our_castling_ &= uint8_t(~(us == WHITE ? WK : BK));
    if (!(rooks & sqbb(r))) our_castling_ &= uint8_t(~(us == WHITE ? WQ : BQ));
  }
  if (P.empty()) {
    recover(o, us, our_castling_, rng, 512, 40000);
    st.recovered = true;
    approximate = true;
  }
  st.after = P.size();
  st.seconds = now_s() - t0;
  return st;
}

size_t Belief::recover(const Obs& o, int side_to_move, uint8_t our_castling, Rng& rng,
                       size_t want, int max_tries) {
  const int them = us ^ 1;
  P.clear();
  // Material: visible pieces can exceed our count after a promotion we never saw.
  int counts[6];
  for (int pt = 0; pt < 6; ++pt) {
    int vis = popcnt(o.pcs[pt] & o.col[them]);
    counts[pt] = std::max(opp_count[pt], vis);
  }
  counts[KING] = 1;
  int to_place[6];
  for (int pt = 0; pt < 6; ++pt) to_place[pt] = counts[pt] - popcnt(o.pcs[pt] & o.col[them]);
  const Bitboard hidden = ~o.vis;
  // Hidden squares directly ahead of our pawns hold a blocker; hidden squares a pawn
  // could capture on must be empty (an enemy there would be visible).
  Bitboard must_fill = 0, must_empty = 0;
  const int up = us == WHITE ? 8 : -8;
  Bitboard pawns = o.pcs[PAWN] & o.col[us];
  for (Bitboard b = pawns; b;) {
    int s = pop_lsb(b);
    must_empty |= PawnAtt[us][s] & hidden;
    int f1 = s + up;
    if (f1 < 0 || f1 > 63) continue;
    if (hidden & sqbb(f1)) {
      must_fill |= sqbb(f1);
    } else if ((sqbb(s) & (us == WHITE ? RANK_2 : RANK_7)) && !(o.col[0] & sqbb(f1)) &&
               !(o.col[1] & sqbb(f1))) {
      int f2 = f1 + up;
      if (hidden & sqbb(f2)) must_fill |= sqbb(f2);
    }
  }
  must_fill &= ~must_empty;
  const Bitboard free_sq = hidden & ~must_empty;
  // Possible en passant squares (a visible enemy pawn that may just have double-pushed).
  std::vector<int> ep_cands;
  if (side_to_move == us) {
    Bitboard rank5 = us == WHITE ? RANK_5 : RANK_4;
    Bitboard ep_pawns = o.pcs[PAWN] & o.col[them] & rank5;
    for (Bitboard b = ep_pawns; b;) {
      int s = pop_lsb(b);
      int behind = us == WHITE ? s + 8 : s - 8;
      if (o.vis & sqbb(behind)) ep_cands.push_back(behind);
    }
  }
  std::vector<int> pieces;
  for (int pt = 0; pt < 6; ++pt)
    for (int k = 0; k < to_place[pt]; ++k) pieces.push_back(pt);
  std::vector<int> fill_list, free_list;
  for (Bitboard b = must_fill; b;) fill_list.push_back(pop_lsb(b));
  HashSet seen;
  seen.reset(want);
  for (int attempt = 0; attempt < max_tries && P.size() < want; ++attempt) {
    Position p;
    p.clear();
    for (int c = 0; c < 2; ++c)
      for (int pt = 0; pt < 6; ++pt) {
        Bitboard b = o.pcs[pt] & o.col[c];
        while (b) p.put(pop_lsb(b), c, pt);
      }
    // Shuffle pieces; the king must be placed, pawns go first to be dropped last.
    std::vector<int> pcs = pieces;
    for (size_t i = pcs.size(); i > 1; --i) std::swap(pcs[i - 1], pcs[rng.below(i)]);
    free_list.clear();
    for (Bitboard b = free_sq & ~must_fill; b;) free_list.push_back(pop_lsb(b));
    for (size_t i = free_list.size(); i > 1; --i) std::swap(free_list[i - 1], free_list[rng.below(i)]);
    bool ok = true;
    size_t next_piece = 0;
    // Fill the forced squares first.
    for (int s : fill_list) {
      if (next_piece >= pcs.size()) {
        ok = false;
        break;
      }
      int pt = pcs[next_piece];
      if (pt == PAWN && (sqbb(s) & (RANK_1 | RANK_8))) {
        // swap in a non-pawn piece if available
        size_t j = next_piece + 1;
        while (j < pcs.size() && pcs[j] == PAWN) ++j;
        if (j == pcs.size()) {
          ok = false;
          break;
        }
        std::swap(pcs[next_piece], pcs[j]);
        pt = pcs[next_piece];
      }
      p.put(s, them, pt);
      ++next_piece;
    }
    if (!ok) continue;
    size_t fi = 0;
    for (; next_piece < pcs.size(); ++next_piece) {
      int pt = pcs[next_piece];
      while (fi < free_list.size() && pt == PAWN && (sqbb(free_list[fi]) & (RANK_1 | RANK_8))) ++fi;
      if (fi >= free_list.size()) {
        if (pt == KING) ok = false;
        break;  // out of room: drop the remaining (non-king) pieces
      }
      p.put(free_list[fi++], them, pt);
    }
    if (!ok || p.king_sq(them) < 0) continue;
    p.side = uint8_t(side_to_move);
    uint8_t theirs = 0;
    const int r = them == WHITE ? 0 : 56;
    if (p.pcs[KING] & p.col[them] & sqbb(r + 4)) {
      if (p.pcs[ROOK] & p.col[them] & sqbb(r + 7)) theirs |= them == WHITE ? WK : BK;
      if (p.pcs[ROOK] & p.col[them] & sqbb(r)) theirs |= them == WHITE ? WQ : BQ;
    }
    p.castling = uint8_t(our_castling | theirs);
    p.ep = NO_SQ;
    if (!ep_cands.empty() && (attempt & 1)) p.ep = uint8_t(ep_cands[rng.below(ep_cands.size())]);
    // The player who just moved cannot have left a capturable king.
    if (mover_king_capturable(p)) continue;
    if (!consistent(p, us, o)) continue;
    if (seen.insert(pos_hash(p))) P.push_back(p);
  }
  if (P.empty()) {
    // Last resort: one board with only the pieces we can see plus a hidden king.
    Position p;
    p.clear();
    for (int c = 0; c < 2; ++c)
      for (int pt = 0; pt < 6; ++pt) {
        Bitboard b = o.pcs[pt] & o.col[c];
        while (b) p.put(pop_lsb(b), c, pt);
      }
    if (p.king_sq(them) < 0) {
      Bitboard cand = hidden & ~must_empty;
      if (cand) p.put(lsb(cand), them, KING);
    }
    p.side = uint8_t(side_to_move);
    p.castling = our_castling;
    p.ep = NO_SQ;
    if (p.king_sq(them) >= 0) P.push_back(p);
  }
  return P.size();
}

}  // namespace fow
