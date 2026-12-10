"""The 48 m tasks rebuilt from CTX: their records split by place, and their samples."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from mars_bench.coarser.artifacts import read_coarser_samples
from mars_bench.coarser.building.artifacts import (
    gap_filled_sample_observation,
    read_sample_observations,
)
from mars_bench.coarser.conequest.artifacts import (
    read_cone_detection_labels,
    read_cone_segmentation_labels,
)
from mars_bench.coarser.conequest.models import (
    ConeDetectionLabel,
    ConeSegmentationLabel,
)
from mars_bench.coarser.configs import DATASET_FOLDER
from mars_bench.coarser.domars.artifacts import read_domars_labels
from mars_bench.coarser.models import CoarserSample
from PIL import Image, ImageDraw

from mars_bench_ctx.configs.schema import TaskConfig, TaskKind
from mars_bench_ctx.dataset.loader import (
    IGNORED,
    DetectionTarget,
    ImageViews,
    TaskRecord,
)
from shared.dataset.split import balanced_kfold_split, square_of


def cone_mask(label: ConeSegmentationLabel, side: int, pixel_m: float) -> np.ndarray:
    """Return which pixels of one sample a cone covers, unresolved cones ignored.

    Args:
        label: The outline of every cone reaching into the sample.
        side: The sample's side in pixels.
        pixel_m: The ground side of one pixel, in metres.

    Returns:
        mask: 1 over a resolved cone, IGNORED over an unresolved one, which wins
            where they overlap, else 0, rows from the north. (H, W)
    """
    mask = Image.new("L", (side, side), 0)
    draw = ImageDraw.Draw(mask)
    east, north = np.asarray(label.outline_east_m), np.asarray(label.outline_north_m)
    ends = [*label.outline_starts[1:], len(east)]
    outlines = zip(label.outline_starts, ends, label.resolved, strict=True)
    for start, end, resolved in sorted(outlines, key=lambda one: not one[2]):
        columns = east[start:end] / pixel_m + side / 2 - 0.5
        rows = side / 2 - north[start:end] / pixel_m - 0.5
        draw.polygon(list(zip(columns, rows)), fill=1 if resolved else IGNORED)
    return np.asarray(mask)


def cone_boxes(label: ConeDetectionLabel, side: int, pixel_m: float) -> DetectionTarget:
    """Return the box of every cone in one sample, unresolved ones as crowd.

    Args:
        label: The box of every cone reaching into the sample.
        side: The sample's side in pixels.
        pixel_m: The ground side of one pixel, in metres.

    Returns:
        target: Each box in pixels, cut to the sample, those cut away dropped.
    """
    half = side / 2
    boxes = np.stack(
        [
            np.asarray(label.west_m) / pixel_m + half,
            half - np.asarray(label.north_m) / pixel_m,
            np.asarray(label.east_m) / pixel_m + half,
            half - np.asarray(label.south_m) / pixel_m,
        ],
        -1,
    ).reshape(-1, 4)
    boxes = np.clip(boxes, 0, side).astype(np.float32)
    kept = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return DetectionTarget(
        boxes[kept],
        np.ones(kept.sum(), np.int64),
        ~np.asarray(label.resolved, bool).reshape(-1)[kept],
    )


def coarser_views(
    sample: CoarserSample, root: Path, fields: Sequence[str]
) -> ImageViews:
    """Return one sample, its observations filled into one, widest first.

    Args:
        sample: The sample.
        root: Where its source sits.
        fields: The acquisition angles the model reads, as the index names them.

    Returns:
        views: The sample as stored, one observation, an angle it lacks NaN.
    """
    observation = gap_filled_sample_observation(
        read_sample_observations(root / DATASET_FOLDER, sample)
    )
    return ImageViews(
        observation.values[None].astype(np.float32),
        observation.measured[None],
        observation.pixel_m,
        np.array(
            [[observation.acquisition.get(name, np.nan) for name in fields]], np.float32
        ),
    )


def coarser_records(
    root: Path, task_config: TaskConfig, pixel_m: float, seed: int
) -> tuple[list[TaskRecord], list[TaskRecord], list[TaskRecord]]:
    """Return a task's samples split by place: by square or by subtile.

    Args:
        root: Where the task's source sits.
        task_config: The task.
        pixel_m: The ground side of one pixel, in metres.
        seed: The run's seed, which fixes the deal.

    Returns:
        training: The training records.
        validation: The validation records.
        test: The test records.
    """
    samples = {one.sample: one for one in read_coarser_samples(root)}
    if task_config.kind == TaskKind.classification:
        labels = read_domars_labels(root)
        targets = [one.label for one in labels]
        strata = targets
        groups = [square_of(one.centre_lat, one.centre_lon) for one in labels]
    else:
        first = samples[next(iter(samples))]
        side = len(coarser_views(first, root, []).values[0])
        if task_config.kind == TaskKind.segmentation:
            labels = read_cone_segmentation_labels(root)
            targets = [cone_mask(one, side, pixel_m) for one in labels]
        else:
            labels = read_cone_detection_labels(root)
            targets = [cone_boxes(one, side, pixel_m) for one in labels]
        strata = [any(one.resolved) for one in labels]
        groups = [one.subtile for one in labels]
    names = [one.sample for one in labels]
    by_name = {
        name: TaskRecord(samples[name], target)
        for name, target in zip(names, targets, strict=True)
    }
    return tuple(
        [by_name[name] for name in held]
        for held in balanced_kfold_split(names, strata, groups, task_config.folds, seed)
    )
