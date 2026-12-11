"""Building the head of one Mars-Bench task."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from mars_multisensor_mae.configs.schema import ModelConfig
from torch import nn

from mars_bench_tasks.architecture.classification import PooledLinearHead
from mars_bench_tasks.architecture.detection import FasterRCNNHead
from mars_bench_tasks.architecture.segmentation import UNetFormerHead
from mars_bench_tasks.configs.schema import (
    ClassificationTaskConfig,
    DetectionTaskConfig,
    TaskConfig,
)
from shared.dataset.images import class_weights
from shared.dataset.models import TaskData


def task_head_builder(
    task_config: TaskConfig,
    data: TaskData,
    model_config: ModelConfig,
    patch: int,
    pixel_m: float,
) -> Callable[[], nn.Module]:
    """Return what draws one head of a Mars-Bench task, MOMO's or Mars-Bench's.

    Args:
        task_config: The task, its type telling what it asks of an image.
        data: The task's records, whose training targets weigh the classes.
        model_config: The pretrained model read.
        patch: The side of one patch in pixels.
        pixel_m: The ground side of one pixel, in metres.

    Returns:
        drawn_head: What draws the head.
    """
    dim, classes = model_config.encoder_dim, task_config.classes
    patch_m = patch * pixel_m
    if isinstance(task_config, DetectionTaskConfig):
        return partial(FasterRCNNHead, dim, classes, patch, patch_m)
    weights = class_weights(data.training, classes, task_config.finetune.balanced)
    if isinstance(task_config, ClassificationTaskConfig):
        return partial(PooledLinearHead, dim, classes, weights)
    return partial(
        UNetFormerHead,
        dim,
        classes,
        weights,
        task_config.finetune.loss,
        task_config.probe,
        patch,
        patch_m,
    )
