"""MOMO's head naming an image's class."""

from __future__ import annotations

from mars_multisensor_mae.architecture.models.context import Context
from timm.layers import trunc_normal_
from torch import Tensor, nn

from shared.architecture.heads.classifier import Classifier


class PooledLinearHead(Classifier):
    """MOMO's classification head: the tokens' mean, normalised, then one linear layer.

    Attributes:
        norm: The norm of the pooled token, timm's fc_norm.
        linear: From the pooled token to each class's score.
    """

    def __init__(self, dim: int, classes: int, weights: Tensor | None) -> None:
        """Build the head as MOMO's fine-tuning starts it.

        Args:
            dim: The token width.
            classes: How many classes there are.
            weights: Each class's weight in the loss, or None for even. (C,)
        """
        super().__init__(weights)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.linear = nn.Linear(dim, classes)
        trunc_normal_(self.linear.weight, std=2e-5)
        nn.init.zeros_(self.linear.bias)

    def forward(self, context: Context) -> Tensor:
        """Return each image's class scores.

        Args:
            context: Every image's tokens, without their CLS.

        Returns:
            scores: One per image and class. (B, C)
        """
        counted = context.readable.unsqueeze(-1)  # (B, S, 1)
        pooled = (context.tokens * counted).sum(1) / counted.sum(1).clamp(min=1)
        return self.linear(self.norm(pooled))
