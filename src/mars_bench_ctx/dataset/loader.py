"""Reading a task's images in batches of the model's CTX patches, with their targets."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import numpy as np
import torch
from mars_bench.coarser.models import CoarserSample
from mars_bench.models import ClassifiedImage, DetectedImage, SegmentedImage
from mars_multisensor_dataset.building.configs import ctx, sharad
from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.load import named_generator
from mars_multisensor_mae.dataset.loader import padded_tokens
from mars_multisensor_mae.dataset.models.patch import (
    InstrumentPatches,
    PatchCoordinates,
    PatchLayout,
    TileSample,
)
from mars_multisensor_mae.dataset.store import DatasetBuild
from torch import Tensor
from torch.utils.data import DataLoader

CTX = ctx.LAYOUT.instrument

IGNORED = 255


class DetectionTarget(NamedTuple):
    """The objects of one image.

    Attributes:
        boxes: Each box's left, top, right and bottom edges in pixels. (N, 4)
        labels: Each box's category, from 1. (N,)
        crowd: Which boxes neither count as found nor as missed. (N,)
    """

    boxes: np.ndarray
    labels: np.ndarray
    crowd: np.ndarray


Target = int | np.ndarray | DetectionTarget

Source = ClassifiedImage | SegmentedImage | DetectedImage | CoarserSample


class TaskRecord(NamedTuple):
    """One image of a task, its pixels read when its batch is.

    Attributes:
        source: What its pixels are read from, a 6 m image or a 48 m sample.
        target: Its class, the class of each pixel with IGNORED where none is
            scored (H, W), or its objects.
    """

    source: Source
    target: Target


class ImageViews(NamedTuple):
    """The observations of one image, cut to whole patches, as stored.

    Attributes:
        values: Each observation standardised by its own scan, zero where nothing
            was measured, rows from the north. (O, H, W)
        measured: Whether each pixel holds a measurement. (O, H, W)
        pixel_m: The ground side of one pixel, in metres.
        acquisition: Each observation's acquisition angles in degrees, NaN where
            unknown. (O, A)
    """

    values: np.ndarray
    measured: np.ndarray
    pixel_m: float
    acquisition: np.ndarray


class TaskBatch(NamedTuple):
    """One batch of a task's images, as the model reads them, and their targets.

    Attributes:
        tokens: CTX's patches over the images, keyed as ODE names it.
        targets: The classes (B,), the classes of every pixel (B, H, W), or each
            image's objects as torchvision's detectors read them.
        items: Which record each image is, in the batch's order.
    """

    tokens: dict[str, Tokens]
    targets: Tensor | list[dict[str, Tensor]]
    items: list[int]


def whole_patch_side(side: int, patch: int) -> int:
    """Return how much of an image side whole patches cover, from its start.

    Args:
        side: The side in pixels.
        patch: The side of one patch in pixels.

    Returns:
        covered: The pixels whole patches cover.
    """
    return side // patch * patch


def flipped_and_turned(
    views: ImageViews, target: Target, draw: random.Random
) -> tuple[ImageViews, Target]:
    """Return an image and its target flipped and turned at random, as MOMO trains.

    Args:
        views: The image.
        target: Its target.
        draw: What draws the flips, each with even odds, and the quarter turns, a
            third of the time.

    Returns:
        views: The image, flipped across and down, then turned.
        target: Its target, moved as the image is.
    """
    values, measured = views.values, views.measured
    for axis in (2, 1):
        if draw.random() < 0.5:
            values, measured = np.flip(values, axis), np.flip(measured, axis)
            if isinstance(target, np.ndarray):
                target = np.flip(target, axis - 1)
            elif isinstance(target, DetectionTarget):
                side = values.shape[axis]
                edges = [2, 0] if axis == 2 else [3, 1]
                boxes = target.boxes.copy()
                boxes[:, edges[::-1]] = side - target.boxes[:, edges]
                target = target._replace(boxes=boxes)
    turns = draw.randrange(1, 4) if draw.random() < 1 / 3 else 0
    for _ in range(turns):
        width = values.shape[2]
        values, measured = np.rot90(values, 1, (1, 2)), np.rot90(measured, 1, (1, 2))
        if isinstance(target, np.ndarray):
            target = np.rot90(target)
        elif isinstance(target, DetectionTarget):
            left, top, right, bottom = target.boxes.T
            target = target._replace(
                boxes=np.stack([top, width - right, bottom, width - left], -1)
            )
    return views._replace(
        values=np.ascontiguousarray(values), measured=np.ascontiguousarray(measured)
    ), (np.ascontiguousarray(target) if isinstance(target, np.ndarray) else target)


def image_patches(views: ImageViews, patch: int) -> InstrumentPatches:
    """Return one image's measured patches as the dataset cuts a CTX observation.

    Args:
        views: The image, cut to whole patches.
        patch: The side of one patch in pixels.

    Returns:
        patches: Every patch holding a measurement, observation by observation, rows
            from the north, each centred in metres on the image centre.
    """
    count, height, width = views.values.shape
    rows, columns = height // patch, width // patch
    per = rows * columns
    cells = np.stack(
        np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij"), -1
    ).reshape(-1, 2)
    position = np.stack(
        [
            (cells[:, 1] * patch + (patch - 1) / 2 - (width - 1) / 2) * views.pixel_m,
            ((height - 1) / 2 - cells[:, 0] * patch - (patch - 1) / 2) * views.pixel_m,
            np.full(per, sharad.AREOID_ROW),
        ],
        -1,
    ).astype(np.float32)
    cut = (count, rows, patch, columns, patch)
    values, measured = (
        one.reshape(cut).transpose(0, 1, 3, 2, 4).reshape(-1, patch, patch)
        for one in (views.values, views.measured)
    )
    kept = measured.any((1, 2))
    coordinates = PatchCoordinates(
        acquisition=np.repeat(views.acquisition, per, 0).astype(np.float32),
        position=np.tile(position, (count, 1)),
        observation=np.repeat(np.arange(count), per),
        cell=np.tile(cells, (count, 1)),
    )
    return InstrumentPatches(
        values[kept].astype(np.float32),
        measured[kept],
        np.empty((int(kept.sum()), 0), np.float32),
        PatchCoordinates(*(one[kept] for one in coordinates)),
    )


def batched_targets(targets: Sequence[Target]) -> Tensor | list[dict[str, Tensor]]:
    """Return some images' targets as one batch.

    Args:
        targets: Each image's target, all of one kind.

    Returns:
        targets: The classes (B,), the classes of every pixel (B, H, W), or each
            image's boxes, labels and crowd flags.
    """
    if isinstance(targets[0], DetectionTarget):
        return [
            {
                "boxes": torch.as_tensor(one.boxes, dtype=torch.float32),
                "labels": torch.as_tensor(one.labels, dtype=torch.int64),
                "iscrowd": torch.as_tensor(one.crowd, dtype=torch.int64),
            }
            for one in targets
        ]
    return torch.as_tensor(np.stack(targets), dtype=torch.int64)


def targets_on(
    targets: Tensor | list[dict[str, Tensor]], device: torch.device
) -> Tensor | list[dict[str, Tensor]]:
    """Return a batch's targets on one device.

    Args:
        targets: The batch's targets.
        device: Where they are moved.

    Returns:
        targets: The same, on the device.
    """
    if isinstance(targets, Tensor):
        return targets.to(device, non_blocking=True)
    return [{key: one.to(device) for key, one in held.items()} for held in targets]


def read_task_batch(
    items: Sequence[int],
    records: Sequence[TaskRecord],
    read_views: Callable[[Source], ImageViews],
    build: DatasetBuild,
    layout: PatchLayout,
    augment: bool,
) -> TaskBatch:
    """Return some records as one batch, normalised as the training build reads CTX.

    Args:
        items: Which records the batch holds.
        records: Every record of the split.
        read_views: What reads one record's image.
        build: The training build, whose constants normalise CTX.
        layout: How CTX is cut into patches.
        augment: Whether each image is flipped and turned at random.

    Returns:
        batch: The images' patches and targets.
    """
    (patch, _) = layout.shapes[CTX]
    samples, targets = [], []
    for item in items:
        views, target = read_views(records[item].source), records[item].target
        if augment:
            views, target = flipped_and_turned(
                views, target, random.Random(random.random())
            )
        sample = TileSample({CTX: image_patches(views, patch)})
        samples.append(build.normalised_sample(sample))
        targets.append(target)
    return TaskBatch(padded_tokens(samples), batched_targets(targets), list(items))


def balanced_class_weights(targets: Sequence[Target], classes: int) -> Tensor:
    """Return each class's weight, the inverse of its frequency, as MOMO balances.

    Args:
        targets: The training images' classes, or the classes of their pixels.
        classes: How many classes there are.

    Returns:
        weights: Every labels' count over the classes' count times the class's own,
            1 for a class never seen. (C,)
    """
    labels = np.concatenate([np.ravel(one) for one in targets])
    counts = np.bincount(labels[labels != IGNORED], minlength=classes)[:classes]
    weights = counts.sum() / (classes * np.maximum(counts, 1))
    return torch.as_tensor(np.where(counts, weights, 1.0), dtype=torch.float32)


def task_loader(
    records: Sequence[TaskRecord],
    read_views: Callable[[Source], ImageViews],
    build: DatasetBuild,
    layout: PatchLayout,
    batch_size: int,
    workers: int,
    training: bool,
    augment: bool,
    seed: int,
) -> DataLoader:
    """Return a split's records in batches, their pixels read as each batch is.

    Args:
        records: The split's records.
        read_views: What reads one record's image.
        build: The training build, whose constants normalise CTX.
        layout: How CTX is cut into patches.
        batch_size: How many images one batch holds.
        workers: How many processes read images beside the model.
        training: Whether the records are shuffled, and augmented when asked.
        augment: Whether training images are flipped and turned at random.
        seed: What fixes the order.

    Returns:
        loader: The records in batches.
    """
    return DataLoader(
        range(len(records)),
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=1 if workers else None,
        pin_memory=True,
        generator=named_generator(
            seed, "loader/train" if training else "loader/validation"
        ),
        collate_fn=partial(
            read_task_batch,
            records=records,
            read_views=read_views,
            build=build,
            layout=layout,
            augment=training and augment,
        ),
    )
