"""The Mars-Bench tasks at 6 m or 48 m: their records, and their images."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
from mars_bench.artifacts import read_class_names
from mars_bench.finer.artifacts import read_finer_split
from mars_bench.models import ClassifiedImage, DetectedImage, SegmentedImage
from mars_multisensor_dataset.building.preprocessing.ctx.models.observation import (
    ScanStatistics,
)
from mars_multisensor_dataset.building.preprocessing.ctx.normalize import (
    normalized_pixels,
)

from mars_bench_tasks.configs.schema import (
    ClassificationTaskConfig,
    MarsBenchConfig,
    TaskConfig,
)
from shared.dataset.images import whole_patch_side
from shared.dataset.models import DetectionTarget, ImageViews, TaskData, TaskRecord

SPLITS = ("train", "val", "test")

PublishedImage = ClassifiedImage | SegmentedImage | DetectedImage


def image_scan_statistics(pixels: np.ndarray, clip: Sequence[float]) -> ScanStatistics:
    """Return what one image is standardised by, as the dataset measures a CTX scan.

    Args:
        pixels: The image. (H, W)
        clip: The low and high percentiles it is clipped at.

    Returns:
        statistics: Its clip bounds, and the mean and std of the clipped image.

    Raises:
        ValueError: When the clipped image holds one value, which no z-score spreads.
    """
    low, high = np.percentile(pixels, clip)
    clipped = np.clip(pixels, low, high)
    if not clipped.std():
        raise ValueError(f"an image holds the single value {low}")
    return ScanStatistics(
        float(low), float(high), float(clipped.mean()), float(clipped.std())
    )


def task_records(root: Path, task: str, split: str, patch: int) -> list[TaskRecord]:
    """Return every image of one split, its target cut to the image's whole patches.

    Args:
        root: Where the tasks of one resolution sit, a folder each.
        task: The task, naming its folder.
        split: The split, train, val or test.
        patch: The side of one patch in pixels.

    Returns:
        records: Each image beside its class, the class of each pixel, or its
            objects, every box of one category.
    """
    records = []
    for image in read_finer_split(task, split, root=root):
        height, width = (whole_patch_side(one, patch) for one in image.image.shape[:2])
        if isinstance(image, ClassifiedImage):
            target = image.label
        elif isinstance(image, SegmentedImage):
            mask = image.mask if image.mask.ndim == 2 else image.mask[..., 0]
            target = mask[:height, :width].astype(np.uint8)
        else:
            boxes = np.clip(image.boxes, 0, [width, height, width, height])
            kept = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            target = DetectionTarget(boxes[kept], np.ones(kept.sum(), np.int64))
        records.append(TaskRecord(image, target))
    return records


def image_views(
    image: PublishedImage,
    channels: Sequence[int],
    patch: int,
    pixel_m: float,
    clip: Sequence[float],
    angles: int,
) -> ImageViews:
    """Return one image as the dataset stores a CTX observation, angles 0.

    Args:
        image: The image as published.
        channels: Its channels read as observations, in order, a grey image's alone.
        patch: The side of one patch in pixels.
        pixel_m: The ground side of one pixel, in metres.
        clip: The percentiles each observation is clipped at.
        angles: How many acquisition angles the model reads.

    Returns:
        views: Each observation cut to whole patches, clipped and standardised by
            its own statistics, its unknown angles 0.
    """
    pixels = image.image[None] if image.image.ndim == 2 else image.image[..., channels]
    pixels = np.moveaxis(pixels, -1, 0) if image.image.ndim == 3 else pixels
    height, width = (whole_patch_side(one, patch) for one in pixels.shape[1:])
    pixels = pixels[:, :height, :width].astype(np.float64)
    measured = np.ones(pixels.shape, bool)
    values = np.stack(
        [
            normalized_pixels(one, held, image_scan_statistics(one, clip))
            for one, held in zip(pixels, measured, strict=True)
        ]
    )
    return ImageViews(
        values.astype(np.float32),
        measured,
        pixel_m,
        np.zeros((len(pixels), angles), np.float32),
    )


def read_task_data(
    root: Path,
    task: str,
    task_config: TaskConfig,
    mars_bench_config: MarsBenchConfig,
    patch: int,
    fields: Sequence[str],
    seed: int,
) -> TaskData:
    """Return one task's records in their published splits.

    Args:
        root: Where the tasks of one resolution sit, a folder each.
        task: The task, naming its folder.
        task_config: The task's image channels.
        mars_bench_config: The images' pixel side and clip.
        patch: The side of one patch in pixels.
        fields: The acquisition angles the model reads, as the index names them.
        seed: The run's seed, which the published splits leave unread.

    Returns:
        data: The records of each split and what reads their images.
    """
    return TaskData(
        *(task_records(root, task, split, patch) for split in SPLITS),
        partial(
            image_views,
            channels=task_config.channels,
            patch=patch,
            pixel_m=mars_bench_config.pixel_m,
            clip=mars_bench_config.clip_percentiles,
            angles=len(fields),
        ),
        read_class_names(root / task)
        if isinstance(task_config, ClassificationTaskConfig)
        else [],
    )
