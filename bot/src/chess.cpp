#include "chess.h"

#include <algorithm>
#include <cstring>

namespace fow {

const int PieceValue[6] = {100, 320, 330, 500, 900, 0};

Bitboard KnightAtt[64], KingAtt[64], PawnAtt[2][64];

namespace {

struct Magic {
  Bitboard mask, magic;
  Bitboard* attacks;
  unsigned shift;
  unsigned index(Bitboard occ) const { return unsigned(((occ & mask) * magic) >> shift); }
};

Magic RookM[64], BishopM[64];
Bitboard RookTable[0x19000], BishopTable[0x1480];

const int RookDeltas[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
const int BishopDeltas[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

Bitboard sliding_attack(const int deltas[4][2], int sq, Bitboard occ) {
  Bitboard att = 0;
  int r0 = rank_of(sq), f0 = file_of(sq);
  for (int d = 0; d < 4; ++d) {
    int r = r0 + deltas[d][0], f = f0 + deltas[d][1];
    while (r >= 0 && r < 8 && f >= 0 && f < 8) {
      int s = r * 8 + f;
      att |= sqbb(s);
      if (occ & sqbb(s)) break;
      r += deltas[d][0];
      f += deltas[d][1];
    }
  }
  return att;
}

struct PRNG {  // xorshift64* (as used for Stockfish's magic search)
  uint64_t s;
  explicit PRNG(uint64_t seed) : s(seed) {}
  uint64_t rand64() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
  }
  uint64_t sparse() { return rand64() & rand64() & rand64(); }
};

void init_magics(Bitboard table[], Magic magics[], const int deltas[4][2]) {
  static const int seeds[8] = {728, 10316, 55013, 32803, 12281, 15100, 16645, 255};
  static Bitboard occupancy[4096], reference[4096];
  static int epoch[4096];
  int cnt = 0, size = 0;
  for (int s = 0; s < 64; ++s) {
    Bitboard rank_bb = RANK_1 << (8 * rank_of(s));
    Bitboard file_bb = FILE_A << file_of(s);
    Bitboard edges = ((RANK_1 | RANK_8) & ~rank_bb) | ((FILE_A | FILE_H) & ~file_bb);
    Magic& m = magics[s];
    m.mask = sliding_attack(deltas, s, 0) & ~edges;
    m.shift = 64 - popcnt(m.mask);
    m.attacks = s == 0 ? table : magics[s - 1].attacks + size;
    Bitboard b = 0;
    size = 0;
    do {
      occupancy[size] = b;
      reference[size] = sliding_attack(deltas, s, b);
      ++size;
      b = (b - m.mask) & m.mask;
    } while (b);
    PRNG rng(seeds[rank_of(s)]);
    for (int i = 0; i < size;) {
      for (m.magic = 0; popcnt((m.magic * m.mask) >> 56) < 6;) m.magic = rng.sparse();
      for (++cnt, i = 0; i < size; ++i) {
        unsigned idx = m.index(occupancy[i]);
        if (epoch[idx] < cnt) {
          epoch[idx] = cnt;
          m.attacks[idx] = reference[i];
        } else if (m.attacks[idx] != reference[i]) {
          break;
        }
      }
    }
  }
}

uint64_t Zob[2][6][64], ZobSide, ZobCastle[16], ZobEp[8];

}  // namespace

Bitboard bishop_attacks(int s, Bitboard occ) {
  const Magic& m = BishopM[s];
  return m.attacks[m.index(occ)];
}
Bitboard rook_attacks(int s, Bitboard occ) {
  const Magic& m = RookM[s];
  return m.attacks[m.index(occ)];
}

uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

void init_tables() {
  static bool done = false;
  if (done) return;
  done = true;
  for (int s = 0; s < 64; ++s) {
    int r = rank_of(s), f = file_of(s);
    KnightAtt[s] = KingAtt[s] = 0;
    PawnAtt[WHITE][s] = PawnAtt[BLACK][s] = 0;
    static const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    for (auto& d : kn) {
      int rr = r + d[0], ff = f + d[1];
      if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) KnightAtt[s] |= sqbb(rr * 8 + ff);
    }
    for (int dr = -1; dr <= 1; ++dr)
      for (int df = -1; df <= 1; ++df) {
        if (!dr && !df) continue;
        int rr = r + dr, ff = f + df;
        if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) KingAtt[s] |= sqbb(rr * 8 + ff);
      }
    for (int df : {-1, 1}) {
      int ff = f + df;
      if (ff < 0 || ff > 7) continue;
      if (r < 7) PawnAtt[WHITE][s] |= sqbb((r + 1) * 8 + ff);
      if (r > 0) PawnAtt[BLACK][s] |= sqbb((r - 1) * 8 + ff);
    }
  }
  init_magics(RookTable, RookM, RookDeltas);
  init_magics(BishopTable, BishopM, BishopDeltas);
  uint64_t st = 0x5EED5EED12345678ULL;
  auto next = [&st]() {
    st += 0x9e3779b97f4a7c15ULL;
    return mix64(st);
  };
  for (auto& a : Zob)
    for (auto& b : a)
      for (auto& c : b) c = next();
  ZobSide = next();
  for (auto& c : ZobCastle) c = next();
  for (auto& c : ZobEp) c = next();
}

// ---------------------------------------------------------------- Position
int Position::piece_on(int s) const {
  Bitboard b = sqbb(s);
  if (!((col[0] | col[1]) & b)) return NO_PIECE;
  for (int pt = 0; pt < 6; ++pt)
    if (pcs[pt] & b) return pt;
  return NO_PIECE;
}

int Position::color_on(int s) const {
  if (col[WHITE] & sqbb(s)) return WHITE;
  if (col[BLACK] & sqbb(s)) return BLACK;
  return -1;
}

void Position::clear() { std::memset(this, 0, sizeof(*this)); ep = NO_SQ; }

void Position::set_start() {
  clear();
  static const int back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
  for (int f = 0; f < 8; ++f) {
    put(f, WHITE, back[f]);
    put(8 + f, WHITE, PAWN);
    put(48 + f, BLACK, PAWN);
    put(56 + f, BLACK, back[f]);
  }
  side = WHITE;
  castling = WK | WQ | BK | BQ;
  ep = NO_SQ;
  halfmove = 0;
}

bool Position::same_state(const Position& o) const {
  for (int i = 0; i < 6; ++i)
    if (pcs[i] != o.pcs[i]) return false;
  if (col[0] != o.col[0] || col[1] != o.col[1] || side != o.side || castling != o.castling)
    return false;
  uint8_t e1 = ep_capture_possible(*this) ? ep : NO_SQ;
  uint8_t e2 = ep_capture_possible(o) ? o.ep : NO_SQ;
  return e1 == e2;
}

// ---------------------------------------------------------------- Movegen
static inline void push_pawn_move(MoveList& ml, int from, int to, bool promo) {
  if (promo) {
    ml.push(mk_move(from, to, QUEEN));
    ml.push(mk_move(from, to, ROOK));
    ml.push(mk_move(from, to, BISHOP));
    ml.push(mk_move(from, to, KNIGHT));
  } else {
    ml.push(mk_move(from, to));
  }
}

void gen_moves_for(const Position& p, int c, bool allow_ep, MoveList& ml) {
  ml.n = 0;
  const Bitboard own = p.col[c], enemy = p.col[c ^ 1], occ = own | enemy;
  Bitboard b = p.pcs[KNIGHT] & own;
  while (b) {
    int s = pop_lsb(b);
    Bitboard t = KnightAtt[s] & ~own;
    while (t) ml.push(mk_move(s, pop_lsb(t)));
  }
  b = (p.pcs[BISHOP] | p.pcs[QUEEN]) & own;
  while (b) {
    int s = pop_lsb(b);
    Bitboard t = bishop_attacks(s, occ) & ~own;
    while (t) ml.push(mk_move(s, pop_lsb(t)));
  }
  b = (p.pcs[ROOK] | p.pcs[QUEEN]) & own;
  while (b) {
    int s = pop_lsb(b);
    Bitboard t = rook_attacks(s, occ) & ~own;
    while (t) ml.push(mk_move(s, pop_lsb(t)));
  }
  b = p.pcs[KING] & own;
  while (b) {
    int s = pop_lsb(b);
    Bitboard t = KingAtt[s] & ~own;
    while (t) ml.push(mk_move(s, pop_lsb(t)));
  }
  // Castling (FowBoard.generate_castling_moves): no attack tests.
  {
    const int rank = c == WHITE ? 0 : 56;
    const int ksq = rank + 4;
    if (p.pcs[KING] & own & sqbb(ksq)) {
      const uint8_t kr = c == WHITE ? WK : BK, qr = c == WHITE ? WQ : BQ;
      const Bitboard rooks = p.pcs[ROOK] & own;
      if ((p.castling & kr) && (rooks & sqbb(rank + 7)) &&
          !(occ & (sqbb(rank + 5) | sqbb(rank + 6))))
        ml.push(mk_move(ksq, rank + 6));
      if ((p.castling & qr) && (rooks & sqbb(rank)) &&
          !(occ & (sqbb(rank + 1) | sqbb(rank + 2) | sqbb(rank + 3))))
        ml.push(mk_move(ksq, rank + 2));
    }
  }
  // Pawns.
  const Bitboard pawns = p.pcs[PAWN] & own;
  const Bitboard last = c == WHITE ? RANK_8 : RANK_1;
  const Bitboard second = c == WHITE ? RANK_2 : RANK_7;
  const int up = c == WHITE ? 8 : -8;
  b = pawns;
  while (b) {
    int s = pop_lsb(b);
    Bitboard t = PawnAtt[c][s] & enemy;
    while (t) {
      int to = pop_lsb(t);
      push_pawn_move(ml, s, to, sqbb(to) & last);
    }
    int to = s + up;
    if (!(occ & sqbb(to))) {
      push_pawn_move(ml, s, to, sqbb(to) & last);
      if ((sqbb(s) & second) && !(occ & sqbb(to + up))) ml.push(mk_move(s, to + up));
    }
  }
  if (allow_ep && p.ep != NO_SQ && !(occ & sqbb(p.ep))) {
    Bitboard cap = pawns & PawnAtt[c ^ 1][p.ep] & (c == WHITE ? RANK_5 : RANK_4);
    while (cap) ml.push(mk_move(pop_lsb(cap), p.ep));
  }
}

void gen_moves_sorted(const Position& p, MoveList& out) {
  gen_moves(p, out);
  std::sort(out.m, out.m + out.n);
}

bool attacked_by(const Position& p, int sq, int by) {
  const Bitboard them = p.col[by], occ = p.occ();
  if (PawnAtt[by ^ 1][sq] & p.pcs[PAWN] & them) return true;
  if (KnightAtt[sq] & p.pcs[KNIGHT] & them) return true;
  if (KingAtt[sq] & p.pcs[KING] & them) return true;
  if (bishop_attacks(sq, occ) & (p.pcs[BISHOP] | p.pcs[QUEEN]) & them) return true;
  if (rook_attacks(sq, occ) & (p.pcs[ROOK] | p.pcs[QUEEN]) & them) return true;
  return false;
}

bool ep_capture_possible(const Position& p) {
  if (p.ep == NO_SQ || (p.occ() & sqbb(p.ep))) return false;
  const int c = p.side;
  return p.pcs[PAWN] & p.col[c] & PawnAtt[c ^ 1][p.ep] & (c == WHITE ? RANK_5 : RANK_4);
}

static inline uint8_t castle_mask_of(int s) {
  switch (s) {
    case 0: return WQ;
    case 7: return WK;
    case 56: return BQ;
    case 63: return BK;
    default: return 0;
  }
}

void make_move(Position& p, Move m) {
  const int from = mv_from(m), to = mv_to(m), promo = mv_promo(m);
  const int us = p.side, them = us ^ 1;
  const int pt = p.piece_on(from);
  const Bitboard fb = sqbb(from), tb = sqbb(to);
  const uint8_t old_ep = p.ep;
  p.ep = NO_SQ;
  bool capture = (p.col[them] & tb) != 0;
  if (pt == KING && (to - from == 2 || from - to == 2)) {
    // Castling: python-chess moves the rook from the corner next to the king.
    const int rank = from & 56;
    const int rfrom = to > from ? rank + 7 : rank, rto = to > from ? rank + 5 : rank + 3;
    p.remove(from);
    p.remove(rfrom);
    p.put(to, us, KING);
    p.put(rto, us, ROOK);
  } else {
    if (capture) p.remove(to);
    if (pt == PAWN && to == old_ep && file_of(from) != file_of(to) && !capture) {
      p.remove(us == WHITE ? to - 8 : to + 8);  // en passant
      capture = true;
    }
    p.pcs[pt] &= ~fb;
    p.col[us] &= ~fb;
    p.put(to, us, promo ? promo : pt);
    if (pt == PAWN) {
      if (to - from == 16 && rank_of(from) == 1) p.ep = uint8_t(from + 8);
      if (from - to == 16 && rank_of(from) == 6) p.ep = uint8_t(from - 8);
    }
  }
  p.castling &= ~(castle_mask_of(from) | castle_mask_of(to));
  if (pt == KING) p.castling &= us == WHITE ? uint8_t(~(WK | WQ)) : uint8_t(~(BK | BQ));
  if (pt == PAWN || capture)
    p.halfmove = 0;
  else if (p.halfmove < 255)
    ++p.halfmove;
  p.side = uint8_t(them);
}

bool has_safe_move(const Position& p) {
  MoveList ml;
  gen_moves(p, ml);
  for (int i = 0; i < ml.n; ++i) {
    Position q = p;
    make_move(q, ml.m[i]);
    if (!mover_king_capturable(q)) return true;
  }
  return false;
}

// ---------------------------------------------------------------- Observations
Bitboard visible_mask(const Position& p, int c) {
  const Bitboard own = p.col[c], enemy = p.col[c ^ 1], occ = own | enemy;
  Bitboard vis = own;
  Bitboard b = p.pcs[KNIGHT] & own;
  while (b) vis |= KnightAtt[pop_lsb(b)];
  b = (p.pcs[BISHOP] | p.pcs[QUEEN]) & own;
  while (b) vis |= bishop_attacks(pop_lsb(b), occ);
  b = (p.pcs[ROOK] | p.pcs[QUEEN]) & own;
  while (b) vis |= rook_attacks(pop_lsb(b), occ);
  b = p.pcs[KING] & own;
  while (b) vis |= KingAtt[pop_lsb(b)];
  {
    const int rank = c == WHITE ? 0 : 56;
    const int ksq = rank + 4;
    if (p.pcs[KING] & own & sqbb(ksq)) {
      const uint8_t kr = c == WHITE ? WK : BK, qr = c == WHITE ? WQ : BQ;
      const Bitboard rooks = p.pcs[ROOK] & own;
      if ((p.castling & kr) && (rooks & sqbb(rank + 7)) &&
          !(occ & (sqbb(rank + 5) | sqbb(rank + 6))))
        vis |= sqbb(rank + 6);
      if ((p.castling & qr) && (rooks & sqbb(rank)) &&
          !(occ & (sqbb(rank + 1) | sqbb(rank + 2) | sqbb(rank + 3))))
        vis |= sqbb(rank + 2);
    }
  }
  const Bitboard pawns = p.pcs[PAWN] & own;
  b = pawns;
  while (b) vis |= PawnAtt[c][pop_lsb(b)] & enemy;
  if (c == WHITE) {
    Bitboard single = (pawns << 8) & ~occ;
    vis |= single | (((single & RANK_3) << 8) & ~occ);
  } else {
    Bitboard single = (pawns >> 8) & ~occ;
    vis |= single | (((single & RANK_6) >> 8) & ~occ);
  }
  if (p.side == c && p.ep != NO_SQ && !(occ & sqbb(p.ep)) &&
      (pawns & PawnAtt[c ^ 1][p.ep] & (c == WHITE ? RANK_5 : RANK_4)))
    vis |= sqbb(p.ep) | sqbb(c == WHITE ? p.ep - 8 : p.ep + 8);
  return vis;  // own pieces plus every pseudo-legal destination (and ep victim)
}

Obs make_obs(const Position& p, int c) {
  Obs o;
  o.vis = visible_mask(p, c);
  o.col[0] = p.col[0] & o.vis;
  o.col[1] = p.col[1] & o.vis;
  for (int i = 0; i < 6; ++i) o.pcs[i] = p.pcs[i] & o.vis;
  return o;
}

bool Obs::operator==(const Obs& o) const {
  if (vis != o.vis || col[0] != o.col[0] || col[1] != o.col[1]) return false;
  for (int i = 0; i < 6; ++i)
    if (pcs[i] != o.pcs[i]) return false;
  return true;
}

bool consistent(const Position& p, int c, const Obs& o) {
  // Cheap content checks first, the visibility computation last.
  if (p.col[c] != o.col[c]) return false;
  if ((p.col[c ^ 1] & o.vis) != o.col[c ^ 1]) return false;
  for (int i = 0; i < 6; ++i)
    if ((p.pcs[i] & o.vis) != o.pcs[i]) return false;
  return visible_mask(p, c) == o.vis;
}

char piece_char(int c, int pt) {
  static const char W[] = "PNBRQK";
  static const char B[] = "pnbrqk";
  return c == WHITE ? W[pt] : B[pt];
}

static int char_piece(char ch, int& color) {
  static const char* L = "pnbrqk";
  for (int i = 0; i < 6; ++i) {
    if (ch == L[i]) {
      color = BLACK;
      return i;
    }
    if (ch == L[i] - 32) {
      color = WHITE;
      return i;
    }
  }
  return NO_PIECE;
}

bool parse_obs(const std::string& s, Obs& o) {
  if (s.size() != 64) return false;
  std::memset(&o, 0, sizeof(o));
  for (int sq = 0; sq < 64; ++sq) {
    char ch = s[sq];
    if (ch == '?') continue;
    o.vis |= sqbb(sq);
    if (ch == '-') continue;
    int color;
    int pt = char_piece(ch, color);
    if (pt == NO_PIECE) return false;
    o.col[color] |= sqbb(sq);
    o.pcs[pt] |= sqbb(sq);
  }
  return true;
}

std::string obs_string(const Obs& o) {
  std::string s(64, '?');
  for (int sq = 0; sq < 64; ++sq) {
    if (!(o.vis & sqbb(sq))) continue;
    s[sq] = '-';
    for (int c = 0; c < 2; ++c)
      if (o.col[c] & sqbb(sq))
        for (int pt = 0; pt < 6; ++pt)
          if (o.pcs[pt] & sqbb(sq)) s[sq] = piece_char(c, pt);
  }
  return s;
}

uint64_t obs_hash(const Obs& o) {
  uint64_t h = 0x243F6A8885A308D3ULL;
  auto add = [&h](uint64_t w) { h = mix64(h ^ (w + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2))); };
  add(o.vis);
  add(o.col[0]);
  add(o.col[1]);
  for (int i = 0; i < 6; ++i) add(o.pcs[i]);
  return h;
}

uint64_t chain_key(uint64_t key, Move m, uint64_t obs_h) {
  return mix64(key * 0x9E3779B97F4A7C15ULL ^ mix64(uint64_t(m) + 0x51ED270B27F0A1C3ULL) ^
               (obs_h + 0x2545F4914F6CDD1DULL));
}

uint64_t pos_hash(const Position& p) {
  uint64_t h = 0;
  for (int c = 0; c < 2; ++c)
    for (int pt = 0; pt < 6; ++pt) {
      Bitboard b = p.pcs[pt] & p.col[c];
      while (b) h ^= Zob[c][pt][pop_lsb(b)];
    }
  if (p.side == BLACK) h ^= ZobSide;
  h ^= ZobCastle[p.castling & 15];
  if (ep_capture_possible(p)) h ^= ZobEp[file_of(p.ep)];
  return h;
}

std::string board_string(const Position& p) {
  std::string s(64, '-');
  for (int sq = 0; sq < 64; ++sq) {
    int pt = p.piece_on(sq);
    if (pt != NO_PIECE) s[sq] = piece_char(p.color_on(sq), pt);
  }
  return s;
}

static std::string sq_name(int s) {
  std::string r;
  r += char('a' + file_of(s));
  r += char('1' + rank_of(s));
  return r;
}

std::string to_fen(const Position& p) {
  std::string f;
  for (int r = 7; r >= 0; --r) {
    int empty = 0;
    for (int fl = 0; fl < 8; ++fl) {
      int s = r * 8 + fl;
      int pt = p.piece_on(s);
      if (pt == NO_PIECE) {
        ++empty;
        continue;
      }
      if (empty) f += char('0' + empty), empty = 0;
      f += piece_char(p.color_on(s), pt);
    }
    if (empty) f += char('0' + empty);
    if (r) f += '/';
  }
  f += p.side == WHITE ? " w " : " b ";
  std::string cs;
  const Bitboard wr = p.pcs[ROOK] & p.col[WHITE], br = p.pcs[ROOK] & p.col[BLACK];
  const bool wk_home = p.pcs[KING] & p.col[WHITE] & sqbb(4);
  const bool bk_home = p.pcs[KING] & p.col[BLACK] & sqbb(60);
  if ((p.castling & WK) && wk_home && (wr & sqbb(7))) cs += 'K';
  if ((p.castling & WQ) && wk_home && (wr & sqbb(0))) cs += 'Q';
  if ((p.castling & BK) && bk_home && (br & sqbb(63))) cs += 'k';
  if ((p.castling & BQ) && bk_home && (br & sqbb(56))) cs += 'q';
  f += cs.empty() ? "-" : cs;
  f += ' ';
  f += ep_capture_possible(p) ? sq_name(p.ep) : "-";
  f += " 0 1";
  return f;
}

std::string move_uci(Move m) {
  if (m == NO_MOVE) return "0000";
  std::string s = sq_name(mv_from(m)) + sq_name(mv_to(m));
  static const char pc[] = " nbrq";
  if (mv_promo(m)) s += pc[mv_promo(m)];
  return s;
}

Move parse_uci(const std::string& s) {
  if (s.size() < 4 || s.size() > 5) return NO_MOVE;
  auto sq = [](char f, char r) -> int {
    if (f < 'a' || f > 'h' || r < '1' || r > '8') return -1;
    return (r - '1') * 8 + (f - 'a');
  };
  int from = sq(s[0], s[1]), to = sq(s[2], s[3]);
  if (from < 0 || to < 0) return NO_MOVE;
  int promo = 0;
  if (s.size() == 5) {
    switch (s[4]) {
      case 'n': promo = KNIGHT; break;
      case 'b': promo = BISHOP; break;
      case 'r': promo = ROOK; break;
      case 'q': promo = QUEEN; break;
      default: return NO_MOVE;
    }
  }
  return mk_move(from, to, promo);
}

}  // namespace fow
