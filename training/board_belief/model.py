"""Small recurrent history encoder and permutation-equivariant board scorer."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .common import OBS_CHARS

TOKEN = {char: index for index, char in enumerate(OBS_CHARS)}
PROMO = {char: index + 1 for index, char in enumerate("nbrq")}


def encode_board(text: str) -> list[int]:
    if len(text) != 64:
        raise ValueError("board encoding needs 64 squares")
    return [TOKEN[char] for char in text]


def encode_history(history: list[dict]) -> list[list[int]]:
    result = []
    for step in history:
        move = step["own_move"]
        if move:
            source = 1 + ord(move[0]) - ord("a") + 8 * (int(move[1]) - 1)
            dest = 1 + ord(move[2]) - ord("a") + 8 * (int(move[3]) - 1)
            promo = PROMO[move[4]] if len(move) == 5 else 0
        else:
            source = dest = promo = 0
        result.append(encode_board(step["observation"]) + [source, dest, promo])
    return result


class BoardRanker(nn.Module):
    def __init__(self, hidden: int = 96, embedding: int = 8):
        super().__init__()
        self.config = {"hidden": hidden, "embedding": embedding}
        self.observation_embedding = nn.Embedding(14, embedding)
        self.square_embedding = nn.Embedding(65, embedding)
        self.promotion_embedding = nn.Embedding(5, embedding)
        self.side_embedding = nn.Embedding(2, embedding)
        self.history_encoder = nn.GRU(68 * embedding, hidden, batch_first=True)
        self.board_embedding = nn.Embedding(13, embedding)
        self.board_encoder = nn.Sequential(nn.Linear(64 * embedding, 128), nn.ReLU(),
                                           nn.Linear(128, hidden), nn.Tanh())
        self.query = nn.Linear(hidden, hidden)
        self.board_bias = nn.Linear(hidden, 1)

    def encode(self, history: torch.Tensor, lengths: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        board = self.observation_embedding(history[..., :64]).flatten(-2)
        source = self.square_embedding(history[..., 64])
        dest = self.square_embedding(history[..., 65])
        promo = self.promotion_embedding(history[..., 66])
        color = self.side_embedding(side)[:, None, :].expand(-1, history.shape[1], -1)
        features = torch.cat((board, source, dest, promo, color), dim=-1)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.history_encoder(packed)
        return self.query(state[-1])

    def score(self, query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        encoded = self.board_encoder(self.board_embedding(candidates).flatten(-2))
        return ((encoded * query[:, None, :]).sum(-1) / math.sqrt(query.shape[-1])
                + self.board_bias(encoded).squeeze(-1))

    def forward(self, history, lengths, side, candidates):
        return self.score(self.encode(history, lengths, side), candidates)
