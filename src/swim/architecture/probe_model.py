"""The model the attentive-probe protocol trains: the probe over the frozen model."""

from __future__ import annotations

from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.load import named_rng
from torch import Tensor, nn

from shared.interface.pretrained import Pretrained
from swim.architecture.components.attentive_probe import AttentiveProbe
from swim.dataset.loader import TARGETS


class AttentiveProbeModel(nn.Module):
    """The attentive probe over the pretrained model, frozen whole and shared.

    Attributes:
        pretrained: The pretrained model itself, frozen whole.
        probe: The attentive probe, reading every instrument's tokens.
    """

    def __init__(
        self, pretrained: Pretrained, dim: int, heads: int, depth: int, seed: int
    ) -> None:
        """Build the model over one pretrained model, frozen whole and left as it is.

        Args:
            pretrained: The pretrained model, shared with every model reading it frozen.
            dim: The token width the pretrained model hands its tokens at.
            heads: How many attention heads the probe runs.
            depth: How many cross-attention blocks the probe stacks.
            seed: What fixes the probe as drawn.
        """
        super().__init__()
        self.pretrained = pretrained.requires_grad_(False)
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
