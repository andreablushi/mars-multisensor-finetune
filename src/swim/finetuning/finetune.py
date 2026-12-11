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
from mars_multisensor_mae.logs.tracker import console_logger
from torch import Tensor
from wandb.sdk.wandb_run import Run

from shared.architecture.benchmark_model import BenchmarkModel
from shared.finetuning.best_weights import BestWeights
from shared.finetuning.optimizer import optimizer_and_schedule
from shared.finetuning.step import trained_step_loss
from shared.logs.benchmark import keyed_scores, log_step
from swim.configs.schema import SwimConfig
from swim.dataset.loader import read_budget_crops_batch
from swim.evaluation.metrics import ice_consistency_scores
from swim.evaluation.predict import predicted_tiles_by_model
from swim.finetuning.loss import mean_squared_error
from swim.logs.benchmark import BENCHMARK, VALIDATION_KEY

log = console_logger(__name__)


def finetune(
    models: Mapping[str, BenchmarkModel],
    build: DatasetBuild,
    training: Sequence[str],
    validation: Sequence[str],
    targets: Mapping[str, np.ndarray],
    spread: np.ndarray,
    layout: PatchLayout,
    budget: Mapping[str, int],
    budget_scale: float,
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
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
        budget: How many patches of each instrument a training tile keeps.
        budget_scale: The most a training batch's budget is multiplied by.
        swim_config: How the heads train and for how many passes over the tiles,
            how often they are validated, and how many tiles one validation batch
            holds.
        workers: How many processes read tiles beside the training.
        seed: What fixes the order of the training tiles and the validation crops.
        device: Where the models run.
        run: The tracked run every step is logged to.
        share: What the share of the tiles trained on is logged as.

    Returns:
        kept: Each model's trained weights at its highest mean validation R2, keyed
            by protocol, then by name.
    """
    settings = swim_config.finetune
    # Each share trains for its passes, never fewer than the fewest steps
    num_steps = max(
        round(settings.passes * len(training) / settings.batch_size),
        settings.min_steps,
    )
    validate_every = math.ceil(num_steps / swim_config.validation.per_share)
    # Training reads budget crops, validation whole tiles as the test does
    training = tile_loader(
        build,
        training,
        layout,
        budget,
        budget_scale,
        seed,
        settings.batch_size,
        workers,
        True,
        True,
        read_batch=partial(
            read_budget_crops_batch, targets=targets, scale=budget_scale
        ),
    )
    validation = tile_loader(
        build,
        validation,
        layout,
        None,
        1.0,
        seed,
        swim_config.evaluation.batch_size,
        workers,
        False,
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
    best = BestWeights(models)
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
                partial(mean_squared_error, target=target, spread=scale, scored=scored),
                settings.max_grad_norm,
                device,
            )
            for protocol, model in models.items()
        }
        log_step(
            run,
            BENCHMARK,
            step,
            {
                f"{protocol}/{share}/train/loss": float(one)
                for protocol, one in losses.items()
            },
        )
        if step % validate_every and step < num_steps:
            continue
        for model in models.values():
            model.eval()
        scores = {
            protocol: ice_consistency_scores(held, targets, share, protocol)
            for protocol, held in predicted_tiles_by_model(
                models, validation, device
            ).items()
        }
        fits = {
            protocol: float(np.mean([one.value for one in held if one.metric == "R2"]))
            for protocol, held in scores.items()
        }
        log_step(
            run,
            BENCHMARK,
            step,
            keyed_scores(
                [one for held in scores.values() for one in held], VALIDATION_KEY
            ),
        )
        for protocol, fit in fits.items():
            log.info("%s %s step %d validation R2 %.4f", protocol, share, step, fit)
        best.keep(models, fits)
        for model in models.values():
            model.train()
    return best.weights
