"""The 6 m tasks as Mars-Bench publishes them: their records, and their images."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from mars_bench.finer.artifacts import read_finer_split
from mars_bench.models import ClassifiedImage, DetectedImage, SegmentedImage
from mars_multisensor_dataset.building.preprocessing.ctx.models.observation import (
    ScanStatistics,
)
from mars_multisensor_dataset.building.preprocessing.ctx.normalize import (
    normalized_pixels,
)

from mars_bench_ctx.configs.schema import TaskConfig
from mars_bench_ctx.dataset.loader import (
    DetectionTarget,
    ImageViews,
    TaskRecord,
    whole_patch_side,
)

FinerImage = ClassifiedImage | SegmentedImage | DetectedImage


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


def finer_records(
    root: Path, task_config: TaskConfig, split: str, patch: int
) -> list[TaskRecord]:
    """Return every image of one split, its target cut to the image's whole patches.

    Args:
        root: Where the 6 m tasks sit, a folder each.
        task_config: The task.
        split: The split, train, val or test.
        patch: The side of one patch in pixels.

    Returns:
        records: Each image beside its class, the class of each pixel, or its
            objects, every box of one category.
    """
    records = []
    for image in read_finer_split(task_config.source, split, root=root):
        height, width = (whole_patch_side(one, patch) for one in image.image.shape[:2])
        if isinstance(image, ClassifiedImage):
            target = image.label
        elif isinstance(image, SegmentedImage):
            mask = image.mask if image.mask.ndim == 2 else image.mask[..., 0]
            target = mask[:height, :width].astype(np.uint8)
        else:
            boxes = np.clip(image.boxes, 0, [width, height, width, height])
            kept = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            target = DetectionTarget(
                boxes[kept], np.ones(kept.sum(), np.int64), np.zeros(kept.sum(), bool)
            )
        records.append(TaskRecord(image, target))
    return records


def finer_views(
    image: FinerImage,
    channels: Sequence[int],
    patch: int,
    pixel_m: float,
    clip: Sequence[float],
    angles: int,
) -> ImageViews:
    """Return one 6 m image as the dataset stores a CTX observation, angles unknown.

    Args:
        image: The image as published.
        channels: Its channels read as observations, in order, a grey image's alone.
        patch: The side of one patch in pixels.
        pixel_m: The ground side of one pixel, in metres.
        clip: The percentiles each observation is clipped at.
        angles: How many acquisition angles the model reads.

    Returns:
        views: Each observation cut to whole patches, clipped and standardised by
            its own statistics, its angles NaN.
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
        np.full((len(pixels), angles), np.nan, np.float32),
    )
