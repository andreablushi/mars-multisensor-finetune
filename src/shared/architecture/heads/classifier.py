"""A head naming an image's class: its loss, its predictions and their score."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.nn import functional


def weighted_f1(predictions: Sequence[np.ndarray], targets: Sequence[int]) -> float:
    """Return the F1 of every class weighted by its count, as MOMO scores.

    Args:
        predictions: Each image's class probabilities. (C,)
        targets: Each image's class.

    Returns:
        f1: sklearn's weighted F1 of the most likely classes.
    """
    return float(
        f1_score(
            targets, np.argmax(predictions, -1), average="weighted", zero_division=0
        )
    )


class Classifier(nn.Module):
    """A head scoring each image's classes, trained on a class-weighted cross-entropy.

    Attributes:
        metric: What its predictions are scored by.
        weights: Each class's weight in the loss, or None for even. (C,)
    """

    metric = "F1"
    score = staticmethod(weighted_f1)

    def __init__(self, weights: Tensor | None) -> None:
        """Hold the class weights, which no checkpoint keeps.

        Args:
            weights: Each class's weight in the loss, or None for even. (C,)
        """
        super().__init__()
        self.register_buffer("weights", weights, persistent=False)

    def loss(self, output: Tensor, targets: Tensor) -> Tensor:
        """Return the class-weighted cross-entropy of a batch.

        Args:
            output: Each image's class scores. (B, C)
            targets: Each image's class. (B,)

        Returns:
            loss: The weighted mean over the images. ()
        """
        return functional.cross_entropy(output.float(), targets, weight=self.weights)

    def predict(self, output: Tensor) -> list[np.ndarray]:
        """Return each image's class probabilities.

        Args:
            output: Each image's class scores. (B, C)

        Returns:
            probabilities: One array per image. (C,)
        """
        return list(output.float().softmax(-1).cpu().numpy())
