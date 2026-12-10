"""A task's test images, each beside its target and every protocol's prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from mars_multisensor_mae.logs.images.panels import (
    ROW_HEIGHT,
    DrawnImage,
    centred_rows,
    spaced_row,
)
from PIL import Image, ImageDraw

from mars_bench_ctx.configs.schema import TaskKind
from mars_bench_ctx.dataset.loader import IGNORED, DetectionTarget, ImageViews, Target

TITLES = {"probe": "Probe", "fine-tune": "Fine-tuning"}

OBJECT_RGB = (255, 64, 64)

IGNORED_RGB = (64, 160, 255)

SHOWN_SCORE = 0.5


def grey_panel(views: ImageViews) -> Image.Image:
    """Return an image's first observation in grey, ROW_HEIGHT high.

    Args:
        views: The image as stored.

    Returns:
        panel: Its 1st to 99th percentile from black to white, nothing measured black.
    """
    values = np.where(views.measured[0], views.values[0], np.nan)
    low, high = np.nanpercentile(values, [1, 99])
    grey = np.nan_to_num(np.clip((values - low) / max(high - low, 1e-6), 0, 1))
    image = Image.fromarray((grey * 255).astype(np.uint8)).convert("RGB")
    return image.resize((ROW_HEIGHT, ROW_HEIGHT), Image.NEAREST)


def masked_panel(grey: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Return an image under the classes of its pixels, the background left grey.

    Args:
        grey: The image, ROW_HEIGHT high.
        mask: Every pixel's class, IGNORED where none is scored. (H, W)

    Returns:
        panel: The objects in red, ignored pixels in blue, over the image. (H, W, 3)
    """
    held = np.asarray(
        Image.fromarray(mask.astype(np.uint8)).resize(grey.size, Image.NEAREST)
    )
    panel = np.asarray(grey).astype(np.float32)
    for value, colour in ((1, OBJECT_RGB), (IGNORED, IGNORED_RGB)):
        panel[held == value] = 0.5 * panel[held == value] + 0.5 * np.array(colour)
    return panel.astype(np.uint8)


def boxed_panel(
    grey: Image.Image, boxes: np.ndarray, crowd: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Return an image with its boxes drawn over it.

    Args:
        grey: The image, ROW_HEIGHT high.
        boxes: Each box's left, top, right and bottom edges in pixels. (N, 4)
        crowd: Which boxes are unresolved. (N,)
        shape: The image's rows and columns of pixels.

    Returns:
        panel: Resolved boxes in red, unresolved ones in blue. (H, W, 3)
    """
    panel = grey.copy()
    draw = ImageDraw.Draw(panel)
    height, width = shape
    scaled = boxes * ROW_HEIGHT / np.array([width, height, width, height])
    for box, unresolved in zip(scaled, crowd, strict=True):
        draw.rectangle(
            list(box), outline=IGNORED_RGB if unresolved else OBJECT_RGB, width=3
        )
    return np.asarray(panel)


def task_image(
    task: str,
    kind: TaskKind,
    views: Sequence[ImageViews],
    targets: Sequence[Target],
    predictions: Mapping[str, Sequence[object]],
) -> DrawnImage:
    """Return some test images beside their targets and each protocol's predictions.

    Args:
        task: The task, as Mars-Bench names it.
        kind: What the task asks of an image.
        views: Each drawn image as stored.
        targets: Each image's target.
        predictions: Each image's prediction, keyed by protocol.

    Returns:
        image: A row per image: the image, then its target and each protocol's
            prediction over it, or the image alone when it is classified. (H, W, 3)
        caption: What the panels are, and each image's classes when classified.
    """
    rows, notes = [], []
    for at, (held, target) in enumerate(zip(views, targets, strict=True)):
        grey = grey_panel(held)
        shape = held.values.shape[1:]
        if kind == TaskKind.classification:
            panels = []
            notes.append(
                f"{at + 1}: truth {target}, "
                + ", ".join(
                    f"{TITLES[protocol]} {int(np.argmax(one[at]))}"
                    for protocol, one in predictions.items()
                )
            )
        elif kind == TaskKind.segmentation:
            panels = [masked_panel(grey, target)] + [
                masked_panel(grey, one[at]) for one in predictions.values()
            ]
        else:
            assert isinstance(target, DetectionTarget)
            panels = [boxed_panel(grey, target.boxes, target.crowd, shape)] + [
                boxed_panel(
                    grey,
                    one[at]["boxes"][one[at]["scores"] > SHOWN_SCORE],
                    np.zeros((one[at]["scores"] > SHOWN_SCORE).sum(), bool),
                    shape,
                )
                for one in predictions.values()
            ]
        rows.append(spaced_row([np.asarray(grey), *panels]))
    shown = [] if notes else ["Ground Truth", *(TITLES[one] for one in predictions)]
    return DrawnImage(
        centred_rows(rows),
        f"{task}: {' | '.join(['Image', *shown])}"
        + "".join(f"; {one}" for one in notes),
    )
