"""The interface of a pretrained model the protocols read, the MAE or a baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy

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
    def finetuned_parts(self) -> list[nn.Module]:
        """Return the parts fine-tuning trains and LoRA adapts.

        Returns:
            parts: The parts, each trained whole.
        """

    @abstractmethod
    def finetuned_blocks(self) -> list[list[nn.Parameter]]:
        """Return the fine-tuned parameters of each level of blocks, then what follows.

        Returns:
            levels: Each level's parameters from the input, the last after every block.
        """

    def finetuned_layers(self) -> list[list[nn.Parameter]]:
        """Return the fine-tuned parameters by layer, as layer decay reads them.

        Returns:
            layers: The parameters outside every block, then each level of blocks
                and what follows them.
        """
        levels = self.finetuned_blocks()
        inside = {id(one) for level in levels for one in level}
        first = [
            one
            for part in self.finetuned_parts()
            for one in part.parameters()
            if id(one) not in inside
        ]
        return [first, *levels]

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
