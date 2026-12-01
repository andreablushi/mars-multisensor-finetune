"""MOMO as a pretrained model: its tokens read as the MAE's, trained whole."""

from __future__ import annotations

from torch import nn

from architecture.components.pretrained import Pretrained


class PretrainedMOMO(Pretrained):
    """MOMO's ViT reading CTX, its `MOMOBaseline` the model, every part fine-tuned."""

    def fine_tuned_parts(self) -> list[nn.Module]:
        """Return MOMO whole.

        Returns:
            parts: MOMO itself.
        """
        return [self.model]
