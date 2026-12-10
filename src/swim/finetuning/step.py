"""One training step of one protocol's model over a batch."""

from __future__ import annotations

import torch
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LambdaLR

from shared.architecture import BenchmarkModel
from swim.finetuning.loss import mean_squared_error


def trained_step_loss(
    model: BenchmarkModel,
    optimizer: torch.optim.AdamW,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
    batch: dict[str, Tokens],
    target: Tensor,
    spread: Tensor,
    scored: Tensor,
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
        batch: Each instrument's patches over the batch, on the device.
        target: SWIM's value of every point of each crop. (B, P * P, Z)
        spread: Each target's standard deviation, which the loss divides by. (Z,)
        scored: Which points each crop is scored on. (B, P * P)
        max_grad_norm: The norm the step's gradient is clipped to.
        device: Where the model runs.

    Returns:
        loss: The batch's loss before the step, detached. ()
    """
    with torch.autocast(device.type, dtype=torch.float16):
        prediction = model(batch).float()  # (B, P * P, Z)
    loss = mean_squared_error(prediction, target, spread, scored)
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return loss.detach()
