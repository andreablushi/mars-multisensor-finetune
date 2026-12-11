"""The attentive head naming an image's class."""

from __future__ import annotations

import torch
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor

from shared.architecture.components.attentive_probe import AttentiveProbe
from shared.architecture.heads.classifier import Classifier


class AttentiveClassificationHead(Classifier):
    """The attentive head asking from the image centre, one query.

    Attributes:
        attentive: The probe whose one point sits at the image centre.
    """

    def __init__(
        self, dim: int, heads: int, depth: int, classes: int, weights: Tensor | None
    ) -> None:
        """Build the head for one token width.

        Args:
            dim: The token width.
            heads: How many attention heads each block runs.
            depth: How many cross-attention blocks are stacked.
            classes: How many classes there are.
            weights: Each class's weight in the loss, or None for even. (C,)
        """
        super().__init__(weights)
        self.attentive = AttentiveProbe(dim, heads, depth, classes, torch.zeros(1, 2))

    def forward(self, context: Context) -> Tensor:
        """Return each image's class scores.

        Args:
            context: Every image's tokens, without their CLS.

        Returns:
            scores: One per image and class. (B, C)
        """
        return self.attentive(context)[:, 0]
