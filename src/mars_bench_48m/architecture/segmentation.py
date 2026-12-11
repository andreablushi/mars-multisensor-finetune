"""The attentive head naming each pixel's class."""

from __future__ import annotations

import torch
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor

from shared.architecture.components.attentive_probe import AttentiveProbe
from shared.architecture.heads.segmenter import Segmenter
from shared.configs.schema import SegmentationLossConfig


class AttentiveSegmentationHead(Segmenter):
    """The attentive head asking from every patch, each scoring its own pixels.

    Attributes:
        attentive: The probe whose points sit at the patch centres, rows from the
            north.
        classes: How many classes there are.
        cells: How many patches run along each side of an image.
        patch: The side of one patch in pixels.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        depth: int,
        classes: int,
        weights: Tensor | None,
        segmentation_config: SegmentationLossConfig,
        cells: int,
        patch: int,
        patch_m: float,
    ) -> None:
        """Build the head for one token width and side of image.

        Args:
            dim: The token width.
            heads: How many attention heads each block runs.
            depth: How many cross-attention blocks are stacked.
            classes: How many classes there are.
            weights: Each class's weight in the cross-entropy, or None for even. (C,)
            segmentation_config: The weight of each loss term.
            cells: How many patches run along each side of an image.
            patch: The side of one patch in pixels.
            patch_m: The ground side of one patch, in metres.
        """
        super().__init__(weights, segmentation_config)
        centres = (torch.arange(cells) + 0.5) * patch_m - cells * patch_m / 2
        north, east = torch.meshgrid(-centres, centres, indexing="ij")
        self.attentive = AttentiveProbe(
            dim,
            heads,
            depth,
            patch * patch * classes,
            torch.stack([east, north], -1).flatten(0, 1),
        )
        self.classes, self.cells, self.patch = classes, cells, patch

    def forward(self, context: Context) -> Tensor:
        """Return every pixel's class scores.

        Args:
            context: Every image's tokens, without their CLS.

        Returns:
            scores: One per pixel and class. (B, C, H, W)
        """
        cells, patch = self.cells, self.patch
        scores = self.attentive(context)  # (B, h * w, p * p * C)
        laid = scores.view(-1, cells, cells, patch, patch, self.classes)
        return laid.permute(0, 5, 1, 3, 2, 4).flatten(4, 5).flatten(2, 3)
