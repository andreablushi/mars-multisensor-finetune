"""LoRA (Hu et al. 2021): a trained low-rank update beside a frozen linear layer."""

from __future__ import annotations

from torch import Tensor, nn


class LoRALinear(nn.Module):
    """A frozen linear layer with a trained low-rank update added to its output.

    Attributes:
        linear: The frozen layer.
        down: From the layer's input to the rank, drawn as a linear layer is.
        up: From the rank to the layer's output, zero at first.
        scale: What the update is multiplied by, alpha over the rank.
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        """Build the update beside one layer, the layer's output left as it was.

        Args:
            linear: The frozen layer.
            rank: The rank of the update.
            alpha: The update's scale times the rank.
        """
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, inputs: Tensor) -> Tensor:
        """Return the layer's output plus the scaled low-rank update.

        Args:
            inputs: The layer's input. (*, I)

        Returns:
            outputs: The updated output. (*, O)
        """
        return self.linear(inputs) + self.scale * self.up(self.down(inputs))
