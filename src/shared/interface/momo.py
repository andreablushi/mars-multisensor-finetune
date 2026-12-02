"""MOMO as a pretrained model: its tokens read as the MAE's, trained whole."""

from __future__ import annotations

from mars_multisensor_mae.evaluation.baselines import MOMOBaseline

from shared.interface.pretrained import Pretrained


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
