"""The models the protocols train: a head over the frozen model, or over a copy."""

from __future__ import annotations

from copy import deepcopy

from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import Tensor, nn

from shared.interface.pretrained import Pretrained


class FrozenModel(nn.Module):
    """A head over the pretrained model, frozen whole and shared.

    Attributes:
        pretrained: The pretrained model itself, frozen whole.
        probe: The head, reading every instrument's tokens.
    """

    def __init__(self, pretrained: Pretrained, probe: nn.Module) -> None:
        """Build the model over one pretrained model, frozen whole and left as it is.

        Args:
            pretrained: The pretrained model, shared with every model reading it frozen.
            probe: The head, as drawn.
        """
        super().__init__()
        self.pretrained = pretrained.requires_grad_(False)
        self.probe = probe

    def forward(self, batch: dict[str, Tokens]) -> Tensor:
        """Return the head's output over one batch.

        Args:
            batch: Each instrument's patches over the batch, on the device.

        Returns:
            output: What the head hands back.
        """
        return self.probe(self.pretrained(batch))


class FinetunedModel(nn.Module):
    """A head over a pretrained model's copy, its fine-tuned parts trained.

    Attributes:
        pretrained: A copy of the pretrained model, its fine-tuned parts left to train.
        probe: The head, reading every instrument's tokens.
    """

    def __init__(self, pretrained: Pretrained, probe: nn.Module) -> None:
        """Build the model over a copy of one pretrained model, left as it is.

        Args:
            pretrained: The pretrained model, copied and left untouched.
            probe: The head, as drawn.
        """
        super().__init__()
        self.pretrained = deepcopy(pretrained).requires_grad_(False)
        for part in self.pretrained.finetuned_parts:
            part.requires_grad_(True)
        self.probe = probe

    def forward(self, batch: dict[str, Tokens]) -> Tensor:
        """Return the head's output over one batch.

        Args:
            batch: Each instrument's patches over the batch, on the device.

        Returns:
            output: What the head hands back.
        """
        return self.probe(self.pretrained(batch))
