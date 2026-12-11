"""Scoring one task's test images with every protocol's model, and drawing some."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.logs.images.panels import DrawnImage

from shared.architecture.benchmark_model import BenchmarkModel
from shared.dataset.images import task_loader
from shared.dataset.models import TaskData
from shared.evaluation.predict import split_result
from shared.logs.benchmark import Score
from shared.logs.images.task import drawn_records, task_image


def evaluate(
    models: Mapping[str, BenchmarkModel],
    data: TaskData,
    build: DatasetBuild,
    layout: PatchLayout,
    batch_size: int,
    qualitative: int,
    task: str,
    workers: int,
    seed: int,
    device: torch.device,
) -> tuple[list[Score], DrawnImage]:
    """Return every model's test scores on one task, and some test images drawn.

    Args:
        models: Each protocol's model, on the device, trained.
        data: The task's records and what reads their images.
        build: The training build, whose constants normalise CTX.
        layout: How CTX is cut into patches.
        batch_size: How many images one batch holds.
        qualitative: How many test images are drawn.
        task: The task, as Mars-Bench names it.
        workers: How many processes read images beside the models.
        seed: What fixes the images drawn.
        device: Where the models run.

    Returns:
        scores: Each protocol's test loss and metric.
        image: The drawn test images, their targets and predictions.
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
    result = split_result(models, loader, data.test, device)
    scores = [
        Score({"task": task, "protocol": protocol}, metric, value)
        for protocol, held in result.scores.items()
        for metric, value in held.items()
    ]
    drawn = drawn_records(data.test, qualitative, seed)
    image = task_image(
        task,
        data.class_names,
        [data.test[at] for at in drawn],
        [data.read_views(data.test[at].source) for at in drawn],
        {
            protocol: [held[at] for at in drawn]
            for protocol, held in result.predictions.items()
        },
    )
    return scores, image
