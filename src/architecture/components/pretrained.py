"""The interface of a pretrained model the protocols read, the MAE or a baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.architecture.models.context import Context
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import nn


class Pretrained(nn.Module, ABC):
    """A pretrained model handing every instrument's tokens, and the parts it trains.

    Attributes:
        model: The model itself, with the parts reading its tokens needs.
    """

    def __init__(self, model: nn.Module) -> None:
        """Hold one model, its weights left as they are.

        Args:
            model: The model, whose `embed_tokens` hands an `EncodedBatch`.
        """
        super().__init__()
        self.model = model

    @abstractmethod
    def fine_tuned_parts(self) -> list[nn.Module]:
        """Return the parts fine-tuning trains and LoRA adapts.

        Returns:
            parts: The parts, each trained whole.
        """

    def frozen_copy(self, weights_shared: bool) -> Pretrained:
        """Return a copy, every weight frozen.

        Args:
            weights_shared: Whether the copy reads these weights, else copies of them.

        Returns:
            copy: The copy.
        """
        memo = {id(one): one for one in self.parameters()} if weights_shared else {}
        return deepcopy(self, memo).requires_grad_(False)

    def forward(self, batch: dict[str, Tokens]) -> Context:
        """Return every instrument's tokens of one batch, side by side, without CLS.

        Args:
            batch: Each instrument's patches over the batch, on the device.

        Returns:
            context: Each instrument's tokens, their centres and which of them count.
        """
        return self.model.embed_tokens(batch).patch_tokens_context()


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
