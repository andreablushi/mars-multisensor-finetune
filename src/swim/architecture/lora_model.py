"""The model the LoRA protocol trains: the probe over a pretrained model with LoRA."""

from __future__ import annotations

from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.load import named_rng
from torch import Tensor, nn

from shared.interface.pretrained import Pretrained
from swim.architecture.components.attentive_probe import AttentiveProbe
from swim.architecture.components.lora_adapter import LoRALinear
from swim.dataset.loader import TARGETS


def insert_lora_adapters(module: nn.Module, rank: int, alpha: float) -> None:
    """Replace every linear layer inside a module by itself with a LoRA update.

    Args:
        module: The module, changed in place.
        rank: The rank of each update.
        alpha: Each update's scale times the rank.
    """
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, rank, alpha))


class LoRAModel(nn.Module):
    """The attentive probe over the frozen pretrained model, LoRA beside its layers.

    Attributes:
        pretrained: A copy of the pretrained model reading its frozen weights, a LoRA
            update beside each linear layer of its fine-tuned parts.
        probe: The attentive probe, reading every instrument's tokens.
    """

    def __init__(
        self,
        pretrained: Pretrained,
        dim: int,
        heads: int,
        depth: int,
        seed: int,
        rank: int,
        alpha: float,
    ) -> None:
        """Build the model over one pretrained model, its weights shared and kept.

        Args:
            pretrained: The pretrained model, shared with every model reading it frozen.
            dim: The token width the pretrained model hands its tokens at.
            heads: How many attention heads the probe runs.
            depth: How many cross-attention blocks the probe stacks.
            seed: What fixes the updates and the probe as drawn.
            rank: The rank of each update.
            alpha: Each update's scale times the rank.
        """
        super().__init__()
        self.pretrained = pretrained.frozen_copy(True)
        with named_rng(seed, "benchmark/lora"):
            for part in self.pretrained.fine_tuned_parts():
                insert_lora_adapters(part, rank, alpha)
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
