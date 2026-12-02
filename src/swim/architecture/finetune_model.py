"""The model the fine-tune protocol trains: the probe over a pretrained model's copy."""

from __future__ import annotations

from copy import deepcopy

from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.load import named_rng
from torch import Tensor, nn

from shared.interface.pretrained import Pretrained
from swim.architecture.components.attentive_probe import AttentiveProbe
from swim.dataset.loader import TARGETS


class FinetunedModel(nn.Module):
    """The attentive probe over a pretrained model's copy, its fine-tuned parts trained.

    Attributes:
        pretrained: A copy of the pretrained model, its fine-tuned parts left to train.
        probe: The attentive probe, reading every instrument's tokens.
    """

    def __init__(
        self, pretrained: Pretrained, dim: int, heads: int, depth: int, seed: int
    ) -> None:
        """Build the model over a copy of one pretrained model, left as it is.

        Args:
            pretrained: The pretrained model, copied and left untouched.
            dim: The token width the pretrained model hands its tokens at.
            heads: How many attention heads the probe runs.
            depth: How many cross-attention blocks the probe stacks.
            seed: What fixes the probe as drawn.
        """
        super().__init__()
        self.pretrained = deepcopy(pretrained).requires_grad_(False)
        for part in self.pretrained.finetuned_parts:
            part.requires_grad_(True)
        with named_rng(seed, "benchmark/probe"):
            self.probe = AttentiveProbe(dim, heads, depth, len(TARGETS))

    def forward(self, batch: dict[str, Tokens]) -> Tensor:
        """Return every point's prediction of each target over one batch.

        Args:
            batch: Each instrument's patches over the batch, on the device.

        Returns:
            prediction: One per point and target. (B, P * P, Z)
        """
        return self.probe(self.pretrained(batch))
