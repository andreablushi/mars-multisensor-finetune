"""A head over a pretrained model, frozen or fine-tuned: what every protocol trains."""

from __future__ import annotations

from copy import deepcopy

from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import Tensor, nn

from shared.architecture.pretrained import Pretrained


class BenchmarkModel(nn.Module):
    """A head over a pretrained model, shared frozen or copied and fine-tuned.

    Attributes:
        pretrained: The pretrained model itself, frozen, or a copy of it with its
            fine-tuned parts left to train.
        probe: The head, reading every instrument's tokens.
        finetuned: Whether the pretrained model trains too.
    """

    def __init__(
        self, pretrained: Pretrained, probe: nn.Module, finetuned: bool
    ) -> None:
        """Build the model over one pretrained model, its weights left as they are.

        Args:
            pretrained: The pretrained model, shared when frozen, else copied.
            probe: The head, as drawn.
            finetuned: Whether the pretrained model's fine-tuned parts train too.
        """
        super().__init__()
        held = deepcopy(pretrained) if finetuned else pretrained
        self.pretrained = held.requires_grad_(False)
        if finetuned:
            for part in self.pretrained.finetuned_parts:
                part.requires_grad_(True)
        self.probe = probe
        self.finetuned = finetuned

    def forward(self, batch: dict[str, Tokens]) -> Tensor:
        """Return the head's output over one batch.

        Args:
            batch: Each instrument's patches over the batch, on the device.

        Returns:
            output: What the head hands back.
        """
        return self.probe(self.pretrained(batch))

    def trained_weights(self) -> dict[str, Tensor]:
        """Return a copy of the weights training changes: the head's and the trained.

        Returns:
            weights: The trained parameters and the head's buffers, keyed by name.
        """
        trained = {name for name, one in self.named_parameters() if one.requires_grad}
        return {
            name: one.detach().cpu().clone()
            for name, one in self.state_dict().items()
            if name in trained or name.startswith("probe.")
        }
