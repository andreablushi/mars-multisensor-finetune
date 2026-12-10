"""The heads naming an image's class: MOMO's pooled linear head, and the attentive."""

from __future__ import annotations

import numpy as np
import torch
from mars_multisensor_mae.architecture.models.context import Context
from timm.layers import trunc_normal_
from torch import Tensor, nn
from torch.nn import functional

from shared.architecture.components.attentive_probe import AttentiveProbe


class Classifier(nn.Module):
    """A head scoring each image's classes, trained on a class-weighted cross-entropy.

    Attributes:
        weights: Each class's weight in the loss, or None for even. (C,)
    """

    def __init__(self, weights: Tensor | None) -> None:
        """Hold the class weights, which no checkpoint keeps.

        Args:
            weights: Each class's weight in the loss, or None for even. (C,)
        """
        super().__init__()
        self.register_buffer("weights", weights, persistent=False)

    def loss(self, output: Tensor, target: Tensor) -> Tensor:
        """Return the class-weighted cross-entropy of a batch.

        Args:
            output: Each image's class scores. (B, C)
            target: Each image's class. (B,)

        Returns:
            loss: The weighted mean over the images. ()
        """
        return functional.cross_entropy(output.float(), target, weight=self.weights)

    def predict(self, output: Tensor) -> list[np.ndarray]:
        """Return each image's class probabilities.

        Args:
            output: Each image's class scores. (B, C)

        Returns:
            probabilities: One array per image. (C,)
        """
        return list(output.float().softmax(-1).cpu().numpy())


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
