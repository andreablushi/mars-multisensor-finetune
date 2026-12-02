"""Training every protocol's model on the same batches, kept at its best validation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import chain, repeat

import numpy as np
import torch
from mars_multisensor_mae.dataset.loader import tile_loader
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from torch import Tensor
from wandb.sdk.wandb_run import Run

from swim.architecture import BenchmarkModel
from swim.configs.schema import SwimConfig
from swim.dataset.loader import read_budget_crops_batch, read_covering_crops_batch
from swim.finetuning.optimizer import optimizer_and_schedule
from swim.finetuning.step import trained_step_loss
from swim.finetuning.validate import best_validation_weights, validation_scores
from swim.logs.benchmark import log_step, log_validation


def finetune(
    models: Mapping[str, BenchmarkModel],
    build: DatasetBuild,
    training: Sequence[str],
    validation: Sequence[str],
    targets: Mapping[str, np.ndarray],
    spread: np.ndarray,
    layout: PatchLayout,
    budget: Mapping[str, int],
    swim_config: SwimConfig,
    workers: int,
    seed: int,
    device: torch.device,
    run: Run,
    share: str,
) -> dict[str, dict[str, Tensor]]:
    """Return every model's trained weights, each at its best validation.

    Args:
        models: Each protocol's model, on the device, only its parameters asking
            for gradients trained.
        build: The build the tiles are read from.
        training: The training tiles.
        validation: The validation tiles.
        targets: SWIM's value of every point for each target, keyed by the
            tile. (P * P, Z)
        spread: Each target's standard deviation, which the loss divides by. (Z,)
        layout: How each instrument read is cut into patches, and the shape the
            model reads one in.
        budget: How many patches of each instrument a training tile keeps.
        swim_config: How the heads train and for how many passes over the tiles,
            how often they are validated, and how many tiles one validation batch
            holds.
        workers: How many processes read tiles beside the training.
        seed: What fixes the order of the training tiles and the validation crops.
        device: Where the models run.
        run: The tracked run every step is logged to.
        share: What the share of the tiles trained on is logged as.

    Returns:
        kept: Each model's trained parameters at its highest mean validation R2,
            keyed by protocol, then by parameter.
    """
    settings = swim_config.finetune
    # Each share trains for its passes, never fewer than the fewest steps
    num_steps = max(
        round(settings.passes * len(training) / settings.batch_size),
        settings.min_steps,
    )
    validate_every = math.ceil(num_steps / swim_config.validation.per_share)
    # Training reads budget crops, validation the covering crops the test reads
    training = tile_loader(
        build,
        training,
        layout,
        budget,
        settings.budget_scale,
        seed,
        settings.batch_size,
        workers,
        True,
        True,
        read_batch=partial(
            read_budget_crops_batch, targets=targets, scale=settings.budget_scale
        ),
    )
    validation = tile_loader(
        build,
        validation,
        layout,
        budget,
        1.0,
        seed,
        swim_config.evaluation.batch_size,
        workers,
        False,
        read_batch=partial(read_covering_crops_batch, targets=targets),
    )
    optimizers = {
        protocol: optimizer_and_schedule(
            model, settings, round(num_steps * settings.warmup_share), num_steps
        )
        for protocol, model in models.items()
    }
    # Each protocol has its own scaler, so an overflow skips only its own step
    scalers = {protocol: torch.amp.GradScaler(device.type) for protocol in models}
    scale = torch.as_tensor(spread, device=device)
    best, kept = dict.fromkeys(models, -math.inf), {}
    batches = chain.from_iterable(repeat(training))
    for model in models.values():
        model.train()
    for step in range(1, num_steps + 1):
        batch = next(batches)
        tokens = {name: one.to(device) for name, one in batch.tokens.items()}
        target = torch.as_tensor(batch.targets, device=device)
        scored = torch.as_tensor(batch.scored, device=device)
        losses = {
            protocol: trained_step_loss(
                model,
                *optimizers[protocol],
                scalers[protocol],
                tokens,
                target,
                scale,
                scored,
                settings.max_grad_norm,
                device,
            )
            for protocol, model in models.items()
        }
        log_step(run, step, share, {name: float(one) for name, one in losses.items()})
        if step % validate_every and step < num_steps:
            continue
        for model in models.values():
            model.eval()
        scores = validation_scores(models, validation, targets, share, device)
        log_validation(run, step, scores)
        best, kept = best_validation_weights(models, scores, best, kept, share, step)
        for model in models.values():
            model.train()
    return kept
