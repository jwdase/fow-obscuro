"""Reference Fog-of-War rules on python-chess, restating referee/referee.py.

The course referee (referee/referee.py) is the authority. This module restates
the three pieces of it the engine tests need -- FowBoard's castling rule, the
observation function and the terminal test -- so test vectors can be generated
without importing the referee itself. tests/test_reference_matches_referee.py
checks this module against the real referee when it is importable.
"""
from __future__ import annotations

import chess


class FowBoard(chess.Board):
    """python-chess pseudo-legal moves; castling ignores attacked squares."""

    def generate_castling_moves(self, from_mask=chess.BB_ALL, to_mask=chess.BB_ALL):
        rank = 0 if self.turn == chess.WHITE else 7
        king = chess.square(4, rank)
        if not (from_mask & chess.BB_SQUARES[king]):
            return
        if self.piece_at(king) != chess.Piece(chess.KING, self.turn):
            return
        if self.promoted & chess.BB_SQUARES[king]:
            return
        rights = self.clean_castling_rights()
        for rook_file, target_file, empty_files in [(7, 6, (5, 6)), (0, 2, (1, 2, 3))]:
            rook = chess.square(rook_file, rank)
            target = chess.square(target_file, rank)
            if not (rights & chess.BB_SQUARES[rook] and to_mask & chess.BB_SQUARES[target]):
                continue
            if self.piece_at(rook) != chess.Piece(chess.ROOK, self.turn):
                continue
            if any(self.piece_at(chess.square(f, rank)) for f in empty_files):
                continue
            yield chess.Move(king, target)


def fow_moves(board: FowBoard):
    return list(board.generate_pseudo_legal_moves())


def observation(board: FowBoard, side: chess.Color) -> str:
    view = board.copy(stack=False)
    view.turn = side
    if side != board.turn:
        view.ep_square = None
    visible = chess.SquareSet(view.occupied_co[side])
    for move in fow_moves(view):
        visible.add(move.to_square)
        if view.is_en_passant(move):
            visible.add(move.to_square - 8 if side else move.to_square + 8)
    return ''.join((board.piece_at(sq).symbol() if board.piece_at(sq) else '-')
                   if sq in visible else '?' for sq in range(64))


def mover_king_capturable(board: FowBoard) -> bool:
    king = board.king(not board.turn)
    return king is None or board.is_attacked_by(board.turn, king)


def castling_bits(board: chess.Board) -> int:
    rights = board.clean_castling_rights()
    bits = 0
    if rights & chess.BB_H1:
        bits |= 1
    if rights & chess.BB_A1:
        bits |= 2
    if rights & chess.BB_H8:
        bits |= 4
    if rights & chess.BB_A8:
        bits |= 8
    return bits


def board_string(board: chess.Board) -> str:
    return ''.join(board.piece_at(sq).symbol() if board.piece_at(sq) else '-' for sq in range(64))
