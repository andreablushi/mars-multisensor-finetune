"""Training every protocol's model on one task's batches, each stopped at its best."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from torch import Tensor
from torch.optim.lr_scheduler import ConstantLR
from wandb.sdk.wandb_run import Run

from mars_bench_ctx.configs.schema import TaskKind, TrainingConfig
from mars_bench_ctx.dataset.loader import targets_on, task_loader
from mars_bench_ctx.dataset.task import TaskData
from mars_bench_ctx.finetuning.step import trained_step_loss
from mars_bench_ctx.finetuning.validate import kept_at_lowest_loss, split_result
from mars_bench_ctx.logs.benchmark import log_step, log_validation
from shared.architecture import BenchmarkModel
from shared.finetuning.optimizer import optimizer_and_schedule


def finetune(
    models: Mapping[str, BenchmarkModel],
    data: TaskData,
    build: DatasetBuild,
    layout: PatchLayout,
    training_config: TrainingConfig,
    augment: bool,
    kind: TaskKind,
    task: str,
    workers: int,
    seed: int,
    device: torch.device,
    run: Run,
    prefix: str,
) -> dict[str, dict[str, Tensor]]:
    """Return every model's trained weights, each at its lowest validation loss.

    Every protocol steps on the same batches and stops on its own once its
    validation loss has not fallen for the patience's passes, as MOMO stops.

    Args:
        models: Each protocol's model, on the device, only its parameters asking
            for gradients trained.
        data: The task's records and what reads their images.
        build: The training build, whose constants normalise CTX.
        layout: How CTX is cut into patches.
        training_config: The batch, the passes, the patience and the rates.
        augment: Whether training images are flipped and turned at random.
        kind: What the task asks of an image.
        task: The task, as Mars-Bench names it.
        workers: How many processes read images beside the training.
        seed: What fixes the order of the training images.
        device: Where the models run.
        run: The tracked run every step is logged to.
        prefix: The resolution's job type, which the metrics are logged under.

    Returns:
        kept: Each model's trained parameters and head buffers at its lowest
            validation loss, keyed by protocol, then by name.
    """
    loaders = [
        task_loader(
            records,
            data.read_views,
            build,
            layout,
            training_config.batch_size,
            workers,
            training,
            augment,
            seed,
        )
        for records, training in ((data.training, True), (data.validation, False))
    ]
    training, validation = loaders
    num_steps = training_config.epochs * len(training)
    optimizers = {
        protocol: optimizer_and_schedule(
            model,
            training_config,
            training_config.warmup_epochs * len(training),
            num_steps,
        )
        for protocol, model in models.items()
    }
    if not training_config.decay:
        optimizers = {
            protocol: (optimizer, ConstantLR(optimizer, 1.0, 0))
            for protocol, (optimizer, _) in optimizers.items()
        }
    # Each protocol has its own scaler, so an overflow skips only its own step
    scalers = {protocol: torch.amp.GradScaler(device.type) for protocol in models}
    best, kept, waited = dict.fromkeys(models, math.inf), {}, dict.fromkeys(models, 0)
    step = 0
    for epoch in range(1, training_config.epochs + 1):
        active = {
            protocol: model
            for protocol, model in models.items()
            if waited[protocol] < training_config.patience
        }
        if not active:
            break
        for model in active.values():
            model.train()
        for batch in training:
            step += 1
            tokens = {name: one.to(device) for name, one in batch.tokens.items()}
            targets = targets_on(batch.targets, device)
            losses = {
                protocol: trained_step_loss(
                    model,
                    *optimizers[protocol],
                    scalers[protocol],
                    tokens,
                    targets,
                    training_config.max_grad_norm,
                    device,
                )
                for protocol, model in active.items()
            }
            log_step(
                run,
                prefix,
                task,
                step,
                {key: float(one) for key, one in losses.items()},
            )
        for model in active.values():
            model.eval()
        scores = split_result(
            active, validation, data.validation, kind, task, device
        ).scores
        log_validation(run, prefix, step, scores)
        best, kept, waited = kept_at_lowest_loss(
            active, scores, best, kept, waited, epoch
        )
    return kept
