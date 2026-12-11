"""One image of a task, its target, and the batches and splits they come in."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from mars_bench.coarser.models import CoarserSample
from mars_bench.models import ClassifiedImage, DetectedImage, SegmentedImage
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch import Tensor

SPLIT = "benchmark/split"


class DetectionTarget(NamedTuple):
    """The objects of one image.

    Attributes:
        boxes: Each box's left, top, right and bottom edges in pixels. (N, 4)
        labels: Each box's category, from 1. (N,)
    """

    boxes: np.ndarray
    labels: np.ndarray


Target = int | np.ndarray | DetectionTarget

Source = ClassifiedImage | SegmentedImage | DetectedImage | CoarserSample


class TaskRecord(NamedTuple):
    """One image of a task, its pixels read when its batch is.

    Attributes:
        source: What its pixels are read from, a 6 m image or a 48 m sample.
        target: Its class, the class of each pixel (H, W), or its objects.
        labelled_m: The side of the ground at the image's centre its class names,
            in metres, None for the whole image.
    """

    source: Source
    target: Target
    labelled_m: float | None = None


class ImageViews(NamedTuple):
    """The observations of one image, cut to whole patches, as stored.

    Attributes:
        values: Each observation standardised by its own scan, zero where nothing
            was measured, rows from the north. (O, H, W)
        measured: Whether each pixel holds a measurement. (O, H, W)
        pixel_m: The ground side of one pixel, in metres.
        acquisition: Each observation's acquisition angles in degrees, 0 where
            unknown. (O, A)
    """

    values: np.ndarray
    measured: np.ndarray
    pixel_m: float
    acquisition: np.ndarray


class TaskData(NamedTuple):
    """One task's records, split, and what reads their images.

    Attributes:
        training: The training records.
        validation: The validation records.
        test: The test records.
        read_views: What reads one record's image.
        class_names: Each class's name, none for a task of objects.
    """

    training: list[TaskRecord]
    validation: list[TaskRecord]
    test: list[TaskRecord]
    read_views: Callable[[Source], ImageViews]
    class_names: list[str]


class TaskBatch(NamedTuple):
    """One batch of a task's images, as the model reads them, and their targets.

    Attributes:
        tokens: CTX's patches over the images, keyed as ODE names it.
        targets: The classes (B,), the classes of every pixel (B, H, W), or each
            image's objects as torchvision's detectors read them.
    """

    tokens: dict[str, Tokens]
    targets: Tensor | list[dict[str, Tensor]]
