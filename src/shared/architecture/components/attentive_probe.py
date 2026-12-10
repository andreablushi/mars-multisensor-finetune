"""Reading a model's tokens from points on the ground, one query each."""

from __future__ import annotations

import torch
from mars_multisensor_mae.architecture.components.transformer import Transformer
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor, nn
from torch.nn import functional


class AttentiveProbe(nn.Module):
    """Points on the ground asking every token of a sample, as Perceiver IO decodes.

    Attributes:
        query: The token every point asks with, told apart by where it sits. (D)
        points: Where each point sits, east and north in metres, at no delay. (Q, 3)
        blocks: The cross-attention blocks the points read the tokens through.
        predict: From a point's token to its outputs.
    """

    def __init__(
        self, dim: int, heads: int, depth: int, outputs: int, points: Tensor
    ) -> None:
        """Build the probe for one token width and its points.

        Args:
            dim: The token width.
            heads: How many attention heads each block runs.
            depth: How many cross-attention blocks are stacked.
            outputs: How many values a point hands back.
            points: Where each point sits, east and north in metres. (Q, 2)
        """
        super().__init__()
        self.query = nn.Parameter(torch.zeros(dim))  # (D)
        nn.init.normal_(self.query, std=0.02)
        self.register_buffer("points", functional.pad(points.float(), (0, 1)))
        self.blocks = Transformer(dim, heads, depth)
        self.predict = nn.Linear(dim, outputs)

    def forward(self, context: Context) -> Tensor:
        """Return every point's outputs.

        Args:
            context: Every instrument's tokens side by side, without their CLS.

        Returns:
            prediction: The outputs of each point. (B, Q, Z)
        """
        batch, count = context.tokens.shape[:2]
        queries = self.query.expand(batch, len(self.points), -1)  # (B, Q, D)
        keys = torch.cat([context.tokens, queries], dim=1)  # (B, S + Q, D)
        placed = torch.cat(
            [context.position, self.points.expand(batch, -1, -1)], dim=1
        )  # (B, S + Q, 3)
        readable = functional.pad(context.readable, (0, len(self.points)))
        keys = self.blocks(keys, readable.unsqueeze(1), placed, count)
        return self.predict(keys[:, count:])  # (B, Q, Z)
