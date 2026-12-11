"""Building the head of one 48 m task."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from mars_multisensor_mae.configs.schema import ModelConfig
from torch import nn

from mars_bench_48m.architecture.classification import AttentiveClassificationHead
from mars_bench_48m.architecture.segmentation import AttentiveSegmentationHead
from mars_bench_48m.configs.schema import ClassificationTaskConfig, TaskConfig
from shared.dataset.images import class_weights
from shared.dataset.models import TaskData


def task_head_builder(
    task_config: TaskConfig,
    data: TaskData,
    model_config: ModelConfig,
    patch: int,
    pixel_m: float,
) -> Callable[[], nn.Module]:
    """Return what draws one head of a 48 m task, the attentive one.

    Args:
        task_config: The task, its type telling what it asks of an image.
        data: The task's records, whose training targets weigh the classes.
        model_config: The pretrained model read.
        patch: The side of one patch in pixels.
        pixel_m: The ground side of one pixel, in metres.

    Returns:
        drawn_head: What draws the head.
    """
    weights = class_weights(
        data.training, task_config.classes, task_config.finetune.balanced
    )
    shape = (
        model_config.encoder_dim,
        model_config.encoder_heads,
        task_config.probe.depth,
        task_config.classes,
        weights,
    )
    if isinstance(task_config, ClassificationTaskConfig):
        return partial(AttentiveClassificationHead, *shape)
    return partial(
        AttentiveSegmentationHead,
        *shape,
        task_config.finetune.loss,
        len(data.training[0].target) // patch,
        patch,
        patch * pixel_m,
    )
