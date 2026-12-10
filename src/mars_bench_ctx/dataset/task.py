"""One task's records split three ways, and what reads each record's image."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

from mars_bench_ctx.configs.schema import MarsBenchConfig, Resolution, TaskConfig
from mars_bench_ctx.dataset.coarser import coarser_records, coarser_views
from mars_bench_ctx.dataset.finer import finer_records, finer_views
from mars_bench_ctx.dataset.loader import ImageViews, Source, TaskRecord

FINER_SPLITS = ("train", "val", "test")


class TaskData(NamedTuple):
    """One task's records, split, and what reads their images.

    Attributes:
        training: The training records.
        validation: The validation records.
        test: The test records.
        read_views: What reads one record's image.
    """

    training: list[TaskRecord]
    validation: list[TaskRecord]
    test: list[TaskRecord]
    read_views: Callable[[Source], ImageViews]


def read_task_data(
    root: Path,
    resolution: Resolution,
    task_config: TaskConfig,
    mars_bench_config: MarsBenchConfig,
    patch: int,
    fields: Sequence[str],
    seed: int,
) -> TaskData:
    """Return one task's records, its published splits at 6 m, dealt by place at 48 m.

    Args:
        root: Where the resolution's tasks sit, a folder each.
        resolution: The resolution the task is read at.
        task_config: The task.
        mars_bench_config: The resolutions' pixel sides and the 6 m clip.
        patch: The side of one patch in pixels.
        fields: The acquisition angles the model reads, as the index names them.
        seed: The run's seed, which fixes the 48 m deal.

    Returns:
        data: The records of each split and what reads their images.
    """
    pixel_m = getattr(mars_bench_config, resolution).pixel_m
    if resolution == Resolution.finer:
        return TaskData(
            *(finer_records(root, task_config, one, patch) for one in FINER_SPLITS),
            partial(
                finer_views,
                channels=task_config.channels,
                patch=patch,
                pixel_m=pixel_m,
                clip=mars_bench_config.clip_percentiles,
                angles=len(fields),
            ),
        )
    held = root / task_config.source
    return TaskData(
        *coarser_records(held, task_config, pixel_m, seed),
        partial(coarser_views, root=held, fields=fields),
    )
