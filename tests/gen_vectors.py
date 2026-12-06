"""Write random-game test vectors for the C++ rules engine (bot/src/selftest.cpp).

Each output line describes one position and one move played from it:

  board turn castling ep halfmove obsW obsB status n m1..mn played
  next_board next_turn next_castling next_ep next_halfmove next_capturable

status: 0 = game continues, 2 = side to move has no legal move.
Moves are biased toward castling, en passant, promotions and double pushes
so the unusual rules are exercised often.
"""
from __future__ import annotations

import argparse
import random

import chess

from fow_reference import (FowBoard, board_string, castling_bits, fow_moves,
                           mover_king_capturable, observation)


def state_fields(board: FowBoard) -> list[str]:
    ep = board.ep_square if board.ep_square is not None else -1
    return [board_string(board), 'w' if board.turn else 'b', str(castling_bits(board)),
            str(ep), str(min(board.halfmove_clock, 255))]


def pick(board: FowBoard, moves, rng: random.Random):
    safe = []
    for m in moves:
        b = board.copy(stack=False)
        b.push(m)
        if not mover_king_capturable(b):
            safe.append(m)
    pool = safe if safe and rng.random() < 0.97 else moves
    special = [m for m in pool if board.is_castling(m) or board.is_en_passant(m) or m.promotion]
    if special and rng.random() < 0.6:
        return rng.choice(special)
    doubles = [m for m in pool if board.piece_type_at(m.from_square) == chess.PAWN
               and abs(m.to_square - m.from_square) == 16]
    if doubles and rng.random() < 0.25:
        return rng.choice(doubles)
    return rng.choice(pool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=300)
    ap.add_argument('--max-plies', type=int, default=250)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    lines = 0
    with open(args.out, 'w') as out:
        for _ in range(args.games):
            board = FowBoard()
            for _ in range(args.max_plies):
                moves = fow_moves(board)
                status = 0 if moves else 2
                fields = state_fields(board) + [observation(board, chess.WHITE),
                                                observation(board, chess.BLACK), str(status)]
                ucis = sorted(m.uci() for m in moves)
                fields += [str(len(ucis))] + ucis
                if not moves:
                    out.write(' '.join(fields + ['-']) + '\n')
                    lines += 1
                    break
                move = pick(board, moves, rng)
                board.push(move)
                fields += [move.uci()] + state_fields(board) + [str(int(mover_king_capturable(board)))]
                out.write(' '.join(fields) + '\n')
                lines += 1
                if mover_king_capturable(board):
                    break
    print(f'wrote {lines} positions to {args.out}')


if __name__ == '__main__':
    main()
