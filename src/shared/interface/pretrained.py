"""The interface of a pretrained model the protocols read, the MAE or a baseline."""

from __future__ import annotations

from collections.abc import Sequence

from mars_multisensor_mae.architecture.models.context import Context
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import nn


class Pretrained(nn.Module):
    """A pretrained model handing every instrument's tokens, and the parts it trains.

    Attributes:
        model: The model itself, with the parts reading its tokens needs.
        finetuned_parts: The parts fine-tuning trains and LoRA adapts, each whole.
        finetuned_layers: The fine-tuned parameters outside every block, then each
            level of blocks and what follows them, as layer decay reads them.
    """

    def __init__(
        self,
        model: nn.Module,
        finetuned_parts: Sequence[nn.Module],
        finetuned_blocks: Sequence[list[nn.Parameter]],
    ) -> None:
        """Hold one model, its weights left as they are, and the parts it trains.

        Args:
            model: The model, whose `embed_tokens` hands an `EncodedBatch`.
            finetuned_parts: The parts fine-tuning trains and LoRA adapts.
            finetuned_blocks: The fine-tuned parameters of each level of blocks from
                the input, the last after every block.
        """
        super().__init__()
        self.model = model
        self.finetuned_parts = list(finetuned_parts)
        inside = {id(one) for level in finetuned_blocks for one in level}
        self.finetuned_layers = [
            [
                one
                for part in finetuned_parts
                for one in part.parameters()
                if id(one) not in inside
            ],
            *finetuned_blocks,
        ]

    def forward(self, batch: dict[str, Tokens]) -> Context:
        """Return every instrument's tokens of one batch, side by side, without CLS.

        Args:
            batch: Each instrument's patches over the batch, on the device.

        Returns:
            context: Each instrument's context after its CLS, in their order.
        """
        encoded = self.model.embed_tokens(batch)
        return Context.joined(
            [
                Context(*(part[:, 1:] for part in held))
                for held in encoded.instruments.values()
            ]
        )
