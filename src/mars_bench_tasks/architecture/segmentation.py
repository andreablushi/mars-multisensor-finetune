"""MOMO's head naming each pixel's class: its UNetFormer decoder."""

from __future__ import annotations

from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor

from mars_bench_tasks.architecture.components.grid import token_grid
from mars_bench_tasks.architecture.components.unetformer import UNetFormerDecoder
from mars_bench_tasks.configs.schema import UNetFormerConfig
from shared.architecture.heads.segmenter import Segmenter
from shared.configs.schema import SegmentationLossConfig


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
