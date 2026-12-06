// Fog-of-War chess rules engine.
//
// Semantics mirror the course referee (referee.py), which is python-chess with
// FowBoard's castling override:
//   * moves are python-chess *pseudo-legal* moves: no check test at all;
//   * castling needs rights, king on e1/e8, own rook on the corner and empty
//     squares between them, but attacked squares never matter;
//   * an en passant square is set after every double push (python-chess);
//   * a move that leaves the mover's king attacked loses immediately;
//   * a side with no pseudo-legal move loses.
// Square indices follow python-chess: a1 = 0, b1 = 1, ..., h8 = 63, which is
// also the order of the 64-character observation strings.
#pragma once

#include <cstdint>
#include <string>

namespace fow {

using Bitboard = uint64_t;
using Move = uint16_t;  // from | to << 6 | promo << 12 (promo = piece type, 0 = none)

enum : int { WHITE = 0, BLACK = 1 };
enum : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PIECE = 6 };
enum : uint8_t { WK = 1, WQ = 2, BK = 4, BQ = 8 };

constexpr uint8_t NO_SQ = 64;
constexpr Move NO_MOVE = 0;  // a1a1 is never a move

constexpr Bitboard RANK_1 = 0xFFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8, RANK_3 = RANK_1 << 16, RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32, RANK_6 = RANK_1 << 40, RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;
constexpr Bitboard FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;

inline constexpr Bitboard sqbb(int s) { return 1ULL << s; }
inline int lsb(Bitboard b) { return __builtin_ctzll(b); }
inline int popcnt(Bitboard b) { return __builtin_popcountll(b); }
inline int pop_lsb(Bitboard& b) {
  int s = __builtin_ctzll(b);
  b &= b - 1;
  return s;
}
inline int rank_of(int s) { return s >> 3; }
inline int file_of(int s) { return s & 7; }

inline Move mk_move(int from, int to, int promo = 0) {
  return Move(from | (to << 6) | (promo << 12));
}
inline int mv_from(Move m) { return m & 63; }
inline int mv_to(Move m) { return (m >> 6) & 63; }
inline int mv_promo(Move m) { return (m >> 12) & 7; }

void init_tables();  // must be called once before anything else
extern Bitboard KnightAtt[64], KingAtt[64], PawnAtt[2][64];
Bitboard bishop_attacks(int s, Bitboard occ);
Bitboard rook_attacks(int s, Bitboard occ);
inline Bitboard queen_attacks(int s, Bitboard occ) {
  return bishop_attacks(s, occ) | rook_attacks(s, occ);
}

struct Position {
  Bitboard pcs[6];  // by piece type, both colours
  Bitboard col[2];  // by colour
  uint8_t side;      // side to move
  uint8_t castling;  // WK | WQ | BK | BQ
  uint8_t ep;        // python-chess ep_square (set after every double push) or NO_SQ
  uint8_t halfmove;  // 50-move counter (saturating)
  uint8_t pad[4];

  Bitboard occ() const { return col[0] | col[1]; }
  int piece_on(int s) const;
  int color_on(int s) const;  // -1 if empty
  int king_sq(int c) const {
    Bitboard k = pcs[KING] & col[c];
    return k ? lsb(k) : -1;
  }
  void set_start();
  void clear();
  void put(int s, int c, int pt) {
    pcs[pt] |= sqbb(s);
    col[c] |= sqbb(s);
  }
  void remove(int s) {
    Bitboard m = ~sqbb(s);
    for (auto& b : pcs) b &= m;
    col[0] &= m;
    col[1] &= m;
  }
  // Same board, side, castling and *effective* ep (ep only when capturable).
  bool same_state(const Position& o) const;
};

struct MoveList {
  Move m[256];
  int n = 0;
  void push(Move x) { m[n++] = x; }
  bool contains(Move x) const {
    for (int i = 0; i < n; ++i)
      if (m[i] == x) return true;
    return false;
  }
};

// Pseudo-legal moves of colour c as if c were to move; en passant only if allow_ep.
void gen_moves_for(const Position& p, int c, bool allow_ep, MoveList& out);
// FoW legal moves for the side to move (python-chess pseudo-legal + FoW castling).
inline void gen_moves(const Position& p, MoveList& out) { gen_moves_for(p, p.side, true, out); }
// Same, sorted by Move value: a canonical order shared by every node of an infoset.
void gen_moves_sorted(const Position& p, MoveList& out);

void make_move(Position& p, Move m);  // python-chess push() semantics
bool attacked_by(const Position& p, int sq, int by);
// After a move: can the side to move capture the king of the player who just moved?
inline bool mover_king_capturable(const Position& p) {
  int k = p.king_sq(p.side ^ 1);
  return k < 0 || attacked_by(p, k, p.side);
}
bool ep_capture_possible(const Position& p);  // pseudo-legal ep capture for side to move
bool has_safe_move(const Position& p);        // some move does not expose own king

// ---- Observations (referee.observation semantics) ----
Bitboard visible_mask(const Position& p, int c);

struct Obs {  // canonical observation: visibility mask plus contents of visible squares
  Bitboard vis;
  Bitboard col[2];
  Bitboard pcs[6];
  bool operator==(const Obs& o) const;
};
Obs make_obs(const Position& p, int c);
bool parse_obs(const std::string& s, Obs& o);  // 64 chars, a1..h8
std::string obs_string(const Obs& o);
uint64_t obs_hash(const Obs& o);
// Does position p (side to move = p.side) produce observation o for colour c?
bool consistent(const Position& p, int c, const Obs& o);

// ---- Hashing / formatting ----
uint64_t mix64(uint64_t x);
uint64_t pos_hash(const Position& p);  // board + side + castling + effective ep
uint64_t chain_key(uint64_t key, Move m, uint64_t obs_h);  // infoset-key chaining
std::string to_fen(const Position& p);
std::string move_uci(Move m);
Move parse_uci(const std::string& s);  // NO_MOVE if malformed
std::string board_string(const Position& p);
char piece_char(int c, int pt);

// Simple material values in centipawns (used by the fallback evaluator).
extern const int PieceValue[6];

}  // namespace fow
