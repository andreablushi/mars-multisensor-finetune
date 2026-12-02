"""MOMO as a pretrained model: its tokens read as the MAE's, trained whole."""

from __future__ import annotations

from torch import nn

from shared.interface.pretrained import Pretrained


class PretrainedMOMO(Pretrained):
    """MOMO's ViT reading CTX, its `MOMOBaseline` the model, every part fine-tuned."""

    def finetuned_parts(self) -> list[nn.Module]:
        """Return MOMO whole.

        Returns:
            parts: MOMO itself.
        """
        return [self.model]

    def finetuned_blocks(self) -> list[list[nn.Parameter]]:
        """Return each of MOMO's blocks, then its last norm.

        Returns:
            levels: Each block's parameters, then the last norm's.
        """
        return [
            *([*block.parameters()] for block in self.model.blocks),
            [*self.model.norm.parameters()],
        ]
