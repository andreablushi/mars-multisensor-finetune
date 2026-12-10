"""The heads naming each pixel's class: MOMO's UNetFormer decoder, and the attentive."""

from __future__ import annotations

import numpy as np
import torch
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor, nn

from mars_bench_ctx.architecture.components.grid import token_grid
from mars_bench_ctx.architecture.components.unetformer import UNetFormerDecoder
from mars_bench_ctx.configs.schema import SegmentationLossConfig, UNetFormerConfig
from mars_bench_ctx.finetuning.loss import segmentation_loss
from shared.architecture.components.attentive_probe import AttentiveProbe


class Segmenter(nn.Module):
    """A head scoring each pixel's classes, trained on MOMO's segmentation loss.

    Attributes:
        weights: Each class's weight in the cross-entropy, or None for even. (C,)
        segmentation_config: The weight of each loss term.
    """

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

    def loss(self, output: Tensor, target: Tensor) -> Tensor:
        """Return MOMO's segmentation loss of a batch.

        Args:
            output: Every pixel's class scores. (B, C, H, W)
            target: Every pixel's class, IGNORED where none is scored. (B, H, W)

        Returns:
            loss: The weighted sum of its terms. ()
        """
        return segmentation_loss(output, target, self.weights, self.segmentation_config)

    def predict(self, output: Tensor) -> list[np.ndarray]:
        """Return each image's most likely class of every pixel.

        Args:
            output: Every pixel's class scores. (B, C, H, W)

        Returns:
            classes: One map per image. (H, W)
        """
        return list(output.argmax(1).to(torch.uint8).cpu().numpy())


class UNetFormerHead(Segmenter):
    """MOMO's segmentation head: its UNetFormer decoder over the tokens' grid.

    Attributes:
        decoder: MOMO's decoder, from the grid of tokens to every pixel's scores.
        patch: The side of one patch in pixels.
        patch_m: The ground side of one patch, in metres.
    """

    def __init__(
        self,
        dim: int,
        classes: int,
        weights: Tensor | None,
        segmentation_config: SegmentationLossConfig,
        unetformer_config: UNetFormerConfig,
        patch: int,
        patch_m: float,
    ) -> None:
        """Build the head as MOMO's fine-tuning does.

        Args:
            dim: The token width.
            classes: How many classes there are.
            weights: Each class's weight in the cross-entropy, or None for even. (C,)
            segmentation_config: The weight of each loss term.
            unetformer_config: The decoder's channels, windows and dropout.
            patch: The side of one patch in pixels.
            patch_m: The ground side of one patch, in metres.
        """
        super().__init__(weights, segmentation_config)
        self.decoder = UNetFormerDecoder(
            dim,
            unetformer_config.decoder_channels,
            unetformer_config.dropout,
            unetformer_config.window,
            classes,
        )
        self.patch, self.patch_m = patch, patch_m

    def forward(self, context: Context) -> Tensor:
        """Return every pixel's class scores.

        Args:
            context: Every square image's tokens, without their CLS.

        Returns:
            scores: One per pixel and class. (B, C, H, W)
        """
        grid, _ = token_grid(context, self.patch_m)  # (B, D, h, w)
        height, width = grid.shape[-2:]
        return self.decoder(
            grid.flatten(2).transpose(1, 2), height * self.patch, width * self.patch
        )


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
