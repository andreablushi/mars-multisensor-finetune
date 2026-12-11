"""Training every protocol's model on one task's images, each stopped at its best."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import partial

import torch
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.logs.tracker import console_logger
from torch import Tensor
from torch.optim.lr_scheduler import ConstantLR
from wandb.sdk.wandb_run import Run

from shared.architecture.benchmark_model import BenchmarkModel
from shared.configs.schema import ImageFinetuneConfig
from shared.dataset.images import targets_on, task_loader
from shared.dataset.models import TaskData
from shared.evaluation.predict import split_result
from shared.finetuning.best_weights import BestWeights
from shared.finetuning.optimizer import optimizer_and_schedule
from shared.finetuning.step import trained_step_loss
from shared.logs.benchmark import log_step

log = console_logger(__name__)


def finetune(
    models: Mapping[str, BenchmarkModel],
    data: TaskData,
    build: DatasetBuild,
    layout: PatchLayout,
    finetune_config: ImageFinetuneConfig,
    workers: int,
    seed: int,
    device: torch.device,
    run: Run,
    prefix: str,
) -> dict[str, dict[str, Tensor]]:
    """Return every model's trained weights, each at its lowest validation loss.

    Args:
        models: Each protocol's model, on the device, all stepped on the same batches.
        data: The task's records and what reads their images.
        build: The training build, whose constants normalise CTX.
        layout: How CTX is cut into patches.
        finetune_config: The batch, the passes, the rates, and the patience's passes
            without a lower loss that stop a protocol, as MOMO stops.
        workers: How many processes read images beside the training.
        seed: What fixes the order of the training images.
        device: Where the models run.
        run: The tracked run every step is logged to.
        prefix: What the task's metrics are logged under.

    Returns:
        kept: Each model's trained weights, keyed by protocol, then by name.

    Raises:
        FloatingPointError: When a training loss is NaN.
    """
    training, validation = (
        task_loader(
            records,
            data.read_views,
            build,
            layout,
            finetune_config.batch_size,
            workers,
            shuffled,
            shuffled and finetune_config.augment,
            seed,
        )
        for records, shuffled in ((data.training, True), (data.validation, False))
    )
    num_steps = finetune_config.epochs * len(training)
    optimizers = {
        protocol: optimizer_and_schedule(model, finetune_config, 0, num_steps)
        for protocol, model in models.items()
    }
    if not finetune_config.cosine_decay:
        optimizers = {
            protocol: (optimizer, ConstantLR(optimizer, 1.0, 0))
            for protocol, (optimizer, _) in optimizers.items()
        }
    # Each protocol has its own scaler, so an overflow skips only its own step
    scalers = {protocol: torch.amp.GradScaler(device.type) for protocol in models}
    best = BestWeights(models)
    step = 0
    for epoch in range(1, finetune_config.epochs + 1):
        active = {
            protocol: model
            for protocol, model in models.items()
            if best.waited[protocol] < finetune_config.patience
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
                protocol: float(
                    trained_step_loss(
                        model,
                        *optimizers[protocol],
                        scalers[protocol],
                        tokens,
                        partial(model.probe.loss, targets=targets),
                        finetune_config.max_grad_norm,
                        device,
                    )
                )
                for protocol, model in active.items()
            }
            log_step(
                run,
                prefix,
                step,
                {f"{protocol}/train/loss": one for protocol, one in losses.items()},
            )
            if any(math.isnan(one) for one in losses.values()):
                raise FloatingPointError("the training loss is NaN")
        for model in active.values():
            model.eval()
        result = split_result(active, validation, data.validation, device)
        log_step(
            run,
            prefix,
            step,
            {
                f"{protocol}/validation/{metric}": value
                for protocol, held in result.scores.items()
                for metric, value in held.items()
            },
        )
        for protocol, held in result.scores.items():
            log.info("%s epoch %d validation loss %.4f", protocol, epoch, held["loss"])
        best.keep(
            active,
            {protocol: -held["loss"] for protocol, held in result.scores.items()},
        )
    return best.weights
