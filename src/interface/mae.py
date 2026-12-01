"""The MAE as a pretrained model: its tokens read without decoders, encoders trained."""

from __future__ import annotations

from copy import deepcopy

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from torch import nn

from architecture.components.pretrained import Pretrained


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

    def fine_tuned_parts(self) -> list[nn.Module]:
        """Return the instrument encoders and the cross-sensor encoder.

        Returns:
            parts: The encoders and the cross-sensor encoder.
        """
        return [self.model.encoders, self.model.crossencoder]
