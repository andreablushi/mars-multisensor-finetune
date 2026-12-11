"""A head naming each pixel's class: its loss, its predictions and their score."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import segmentation_models_pytorch as smp
import torch
from mars_bench.models import IGNORED
from torch import Tensor, nn
from torch.nn import functional

from shared.configs.schema import SegmentationLossConfig


def boundary_loss(logits: Tensor, target: Tensor, boundary_weight: float) -> Tensor:
    """Return MOMO's boundary loss: each pixel's cross-entropy, raised on a class edge.

    Args:
        logits: Every pixel's class scores. (B, C, H, W)
        target: Every pixel's class, IGNORED where none is scored. (B, H, W)
        boundary_weight: How much more an edge pixel weighs.

    Returns:
        loss: The mean over pixels, an ignored one counted as zero. ()
    """
    kernel = logits.new_ones(1, 1, 3, 3)
    edge = torch.zeros_like(logits[:, 0])
    for one in range(logits.shape[1]):
        held = (target == one).to(logits.dtype).unsqueeze(1)
        inside = (functional.conv2d(held, kernel, padding=1) == 9).to(logits.dtype)
        edge = edge + (held - inside).squeeze(1)
    error = functional.cross_entropy(
        logits, target, reduction="none", ignore_index=IGNORED
    )
    return (error * (1 + boundary_weight * edge)).mean()


def segmentation_loss(
    logits: Tensor,
    target: Tensor,
    weights: Tensor | None,
    segmentation_config: SegmentationLossConfig,
) -> Tensor:
    """Return MOMO's segmentation loss: Dice, class-weighted cross-entropy and boundary.

    Args:
        logits: Every pixel's class scores. (B, C, H, W)
        target: Every pixel's class, IGNORED where none is scored. (B, H, W)
        weights: Each class's weight in the cross-entropy, or None for even. (C,)
        segmentation_config: The weight of each term.

    Returns:
        loss: The weighted sum of the terms. ()
    """
    logits = logits.float()
    dice = smp.losses.DiceLoss("multiclass", from_logits=True, ignore_index=IGNORED)
    entropy = functional.cross_entropy(
        logits, target, weight=weights, ignore_index=IGNORED
    )
    return (
        segmentation_config.dice * dice(logits, target)
        + segmentation_config.cross_entropy * entropy
        + segmentation_config.boundary
        * boundary_loss(logits, target, segmentation_config.boundary_weight)
    )


def foreground_iou(
    predictions: Sequence[np.ndarray], targets: Sequence[np.ndarray]
) -> float:
    """Return the foreground IoU image by image, averaged, as MOMO scores.

    Args:
        predictions: Each image's class of every pixel. (H, W)
        targets: Each image's class of every pixel, IGNORED where none is scored. (H, W)

    Returns:
        iou: The mean over images of smp's binary IoU, 1 for an image empty in both,
            an ignored pixel counted as background in both.
    """
    return float(
        np.nanmean(
            [
                smp.metrics.iou_score(
                    *smp.metrics.get_stats(
                        torch.as_tensor(
                            np.where(target == IGNORED, 0, predicted), dtype=torch.int64
                        )[None, None],
                        torch.as_tensor(
                            np.where(target == IGNORED, 0, target), dtype=torch.int64
                        )[None, None],
                        mode="binary",
                    ),
                    reduction="micro-imagewise",
                ).item()
                for predicted, target in zip(predictions, targets, strict=True)
            ]
        )
    )


class Segmenter(nn.Module):
    """A head scoring each pixel's classes, trained on MOMO's segmentation loss.

    Attributes:
        metric: What its predictions are scored by.
        weights: Each class's weight in the cross-entropy, or None for even. (C,)
        segmentation_config: The weight of each loss term.
    """

    metric = "IoU"
    score = staticmethod(foreground_iou)

    def __init__(
        self, weights: Tensor | None, segmentation_config: SegmentationLossConfig
    ) -> None:
        """Hold the class weights, which no checkpoint keeps, and the loss.

        Args:
            weights: Each class's weight in the cross-entropy, or None for even. (C,)
            segmentation_config: The weight of each loss term.
        """
        super().__init__()
        self.register_buffer("weights", weights, persistent=False)
        self.segmentation_config = segmentation_config

    def loss(self, output: Tensor, targets: Tensor) -> Tensor:
        """Return MOMO's segmentation loss of a batch.

        Args:
            output: Every pixel's class scores. (B, C, H, W)
            targets: Every pixel's class, IGNORED where none is scored. (B, H, W)

        Returns:
            loss: The weighted sum of its terms. ()
        """
        return segmentation_loss(
            output, targets, self.weights, self.segmentation_config
        )

    def predict(self, output: Tensor) -> list[np.ndarray]:
        """Return each image's most likely class of every pixel.

        Args:
            output: Every pixel's class scores. (B, C, H, W)

        Returns:
            classes: One map per image. (H, W)
        """
        return list(output.argmax(1).to(torch.uint8).cpu().numpy())
