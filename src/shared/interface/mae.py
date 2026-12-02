"""The MAE as a pretrained model: its tokens read without decoders, encoders trained."""

from __future__ import annotations

from copy import deepcopy

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from torch import nn

from shared.interface.pretrained import Pretrained


class PretrainedMAE(Pretrained):
    """The MAE without its decoders, its encoders keeping their activations.

    Fine-tuned are the instrument encoders and the cross-sensor encoder: block `i`
    of every encoder is one level, the last joined by the encoders' norms and the
    cross-sensor CLS they feed, then each cross-sensor block, then its last norm.
    """

    def __init__(self, mae: CrossSensorMAE) -> None:
        """Hold the MAE without its decoders, reading the MAE's own weights.

        Args:
            mae: The MAE, left untouched.
        """
        memo = {id(one): one for one in mae.parameters()}
        model = deepcopy(mae, memo | {id(mae.decoders): nn.ModuleDict()})
        encoders, crossencoder = model.encoders.values(), model.crossencoder
        for encoder in encoders:
            encoder.checkpointed = False
        levels = [
            [one for block in level for one in block.parameters()]
            for level in zip(*(encoder.blocks.blocks for encoder in encoders))
        ]
        levels[-1] += [
            one for encoder in encoders for one in encoder.blocks.norm.parameters()
        ] + [crossencoder.cls]
        super().__init__(
            model,
            [model.encoders, crossencoder],
            [
                *levels,
                *([*block.parameters()] for block in crossencoder.blocks.blocks),
                [*crossencoder.blocks.norm.parameters()],
            ],
        )
