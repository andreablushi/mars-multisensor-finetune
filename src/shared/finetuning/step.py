"""One training step of one protocol's model over a batch."""

from __future__ import annotations

from collections.abc import Callable

import torch
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LRScheduler

from shared.architecture.benchmark_model import BenchmarkModel


def trained_step_loss(
    model: BenchmarkModel,
    optimizer: torch.optim.AdamW,
    scheduler: LRScheduler,
    scaler: torch.amp.GradScaler,
    tokens: dict[str, Tokens],
    loss_of: Callable[[object], Tensor],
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
        tokens: Each instrument's patches over the batch, on the device.
        loss_of: What scores the head's output against the batch's targets.
        max_grad_norm: The norm the step's gradient is clipped to.
        device: Where the model runs.

    Returns:
        loss: The batch's loss before the step, detached. ()
    """
    with torch.autocast(device.type, dtype=torch.float16):
        loss = loss_of(model(tokens))
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return loss.detach()
