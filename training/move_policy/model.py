"""A small current-observation policy with a fixed UCI move vocabulary."""
import torch
from torch import nn

from training.board_belief.common import OBS_CHARS
from .data import ACTION_ID, ACTIONS

TOKENS = {char: index for index, char in enumerate(OBS_CHARS)}


class ObservationPolicy(nn.Module):
    def __init__(self, embedding=16, hidden=256, dropout=0.1):
        super().__init__()
        self.config = {"embedding": embedding, "hidden": hidden, "dropout": dropout}
        self.observation_embedding = nn.Embedding(14, embedding)
        self.side_embedding = nn.Embedding(2, embedding)
        self.network = nn.Sequential(nn.Linear(65 * embedding, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, len(ACTIONS)))

    def forward(self, observation, side):
        features = torch.cat((self.observation_embedding(observation).flatten(1), self.side_embedding(side)), 1)
        return self.network(features)

    @torch.no_grad()
    def legal_distribution(self, observation: str, side: int, legal_moves: list[str]) -> dict[str, float]:
        """Normalize over caller-supplied legal actions; never infer legality from truth.

        Current observation alone does not completely determine castling/en passant.
        The live solver must supply these actions from its available information.
        """
        if self.training:
            raise ValueError("call eval() before inference")
        if not legal_moves or len(set(legal_moves)) != len(legal_moves):
            raise ValueError("need distinct legal moves")
        if len(observation) != 64 or side not in (0, 1):
            raise ValueError("invalid observation/side")
        device = next(self.parameters()).device
        inputs = torch.tensor([[TOKENS[c] for c in observation]], device=device)
        logits = self(inputs, torch.tensor([side], device=device))[0]
        probabilities = logits[[ACTION_ID[move] for move in legal_moves]].softmax(0).cpu().tolist()
        return dict(zip(legal_moves, probabilities))
