"""The MAE as a pretrained model: its tokens read without decoders, encoders trained."""

from __future__ import annotations

from copy import deepcopy

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from torch import nn

from shared.interface.pretrained import Pretrained


class PretrainedMAE(Pretrained):
    """The MAE without its decoders, its encoders keeping their activations."""

    def __init__(self, mae: CrossSensorMAE) -> None:
        """Hold the MAE without its decoders, reading the MAE's own weights.

        Args:
            mae: The MAE, left untouched.
        """
        memo = {id(one): one for one in mae.parameters()}
        super().__init__(deepcopy(mae, memo | {id(mae.decoders): nn.ModuleDict()}))
        for encoder in self.model.encoders.values():
            encoder.checkpointed = False

    def finetuned_parts(self) -> list[nn.Module]:
        """Return the instrument encoders and the cross-sensor encoder.

        Returns:
            parts: The encoders and the cross-sensor encoder.
        """
        return [self.model.encoders, self.model.crossencoder]

    def finetuned_blocks(self) -> list[list[nn.Parameter]]:
        """Return the encoders' blocks level by level, then the cross-sensor encoder's.

        Returns:
            levels: Every encoder's block at each depth, the last joined by the
                encoders' norms and the cross-sensor CLS they feed; each cross-sensor
                block; and its last norm.
        """
        encoders, crossencoder = self.model.encoders.values(), self.model.crossencoder
        levels = [
            [one for block in level for one in block.parameters()]
            for level in zip(*(encoder.blocks.blocks for encoder in encoders))
        ]
        levels[-1] += [
            one for encoder in encoders for one in encoder.blocks.norm.parameters()
        ] + [crossencoder.cls]
        return [
            *levels,
            *([*block.parameters()] for block in crossencoder.blocks.blocks),
            [*crossencoder.blocks.norm.parameters()],
        ]
