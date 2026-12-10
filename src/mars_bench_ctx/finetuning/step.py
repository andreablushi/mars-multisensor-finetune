"""One training step of one protocol's model over a batch."""

from __future__ import annotations

import torch
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LRScheduler

from shared.architecture import BenchmarkModel


def trained_step_loss(
    model: BenchmarkModel,
    optimizer: torch.optim.AdamW,
    scheduler: LRScheduler,
    scaler: torch.amp.GradScaler,
    tokens: dict[str, Tokens],
    targets: Tensor | list[dict[str, Tensor]],
    max_grad_norm: float,
    device: torch.device,
) -> Tensor:
    """Return one model's training loss over one batch, its weights stepped on it.

    Args:
        model: The model, on the device, only its parameters asking for gradients
            trained.
        optimizer: The AdamW over its trained parameters.
        scheduler: The schedule its rates follow.
        scaler: Its own gradient scaler, so an overflow skips only its step.
        tokens: CTX's patches over the batch, on the device.
        targets: The batch's targets, on the device.
        max_grad_norm: The norm the step's gradient is clipped to.
        device: Where the model runs.

    Returns:
        loss: The batch's loss before the step, detached. ()

    Raises:
        FloatingPointError: When the loss is NaN, as an unknown angle the model has
            no stand-in for makes it.
    """
    with torch.autocast(device.type, dtype=torch.float16):
        loss = model.probe.loss(model(tokens), targets)
    if torch.isnan(loss):
        raise FloatingPointError("the training loss is NaN")
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return loss.detach()
