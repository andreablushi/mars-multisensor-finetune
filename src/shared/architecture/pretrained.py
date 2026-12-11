"""The pretrained models a benchmark reads: the MAE or MOMO, behind one interface."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.architecture.models.context import Context
from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.evaluation.baselines import MOMOBaseline
from torch import nn


class Pretrained(nn.Module):
    """A pretrained model handing every instrument's tokens, and the parts it trains.

    Attributes:
        model: The model itself, with the parts reading its tokens needs.
        finetuned_parts: The parts fine-tuning trains, each whole.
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
            finetuned_parts: The parts fine-tuning trains.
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


class PretrainedMOMO(Pretrained):
    """MOMO's ViT reading CTX, fine-tuned whole: each block one level, then its norm."""

    def __init__(self, momo: MOMOBaseline) -> None:
        """Hold MOMO, its weights left as they are.

        Args:
            momo: MOMO's ViT, as `MOMOBaseline` builds it.
        """
        super().__init__(
            momo,
            [momo],
            [
                *([*block.parameters()] for block in momo.blocks),
                [*momo.norm.parameters()],
            ],
        )
