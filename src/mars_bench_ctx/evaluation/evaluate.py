"""Predicting one task's test images with every protocol's model, and drawing some."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.logs.images.panels import DrawnImage

from mars_bench_ctx.configs.schema import TaskConfig
from mars_bench_ctx.dataset.loader import task_loader
from mars_bench_ctx.dataset.task import TaskData
from mars_bench_ctx.evaluation.metrics import TaskScore
from mars_bench_ctx.finetuning.validate import split_result
from mars_bench_ctx.logs.images.task import task_image
from shared.architecture import BenchmarkModel


def evaluate(
    models: Mapping[str, BenchmarkModel],
    data: TaskData,
    build: DatasetBuild,
    layout: PatchLayout,
    task_config: TaskConfig,
    task: str,
    batch_size: int,
    workers: int,
    seed: int,
    device: torch.device,
) -> tuple[list[TaskScore], DrawnImage]:
    """Return every model's test scores on one task, and its first test images drawn.

    Args:
        models: Each protocol's model, on the device, trained.
        data: The task's records and what reads their images.
        build: The training build, whose constants normalise CTX.
        layout: How CTX is cut into patches.
        task_config: The task's kind and how many test images are drawn.
        task: The task, as Mars-Bench names it.
        batch_size: How many images one batch holds.
        workers: How many processes read images beside the models.
        seed: What the loader's generator is drawn from.
        device: Where the models run.

    Returns:
        scores: Each protocol's test loss and representative score.
        image: The first test images beside their targets and predictions.
    """
    for model in models.values():
        model.eval()
    loader = task_loader(
        data.test,
        data.read_views,
        build,
        layout,
        batch_size,
        workers,
        False,
        False,
        seed,
    )
    result = split_result(models, loader, data.test, task_config.kind, task, device)
    drawn = range(min(task_config.qualitative, len(data.test)))
    image = task_image(
        task,
        task_config.kind,
        [data.read_views(data.test[at].source) for at in drawn],
        [data.test[at].target for at in drawn],
        {
            protocol: [held[at] for at in drawn]
            for protocol, held in result.predictions.items()
        },
    )
    return result.scores, image
