"""A task's test images: their targets and every protocol's prediction, in colour."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from mars_bench.configs import CLASS_NAMES
from mars_bench.models import IGNORED
from mars_multisensor_mae.configs.load import named_sample
from mars_multisensor_mae.logs.images.panels import (
    EMPTY_RGB,
    ROW_HEIGHT,
    DrawnImage,
    spaced_row,
)
from PIL import Image, ImageDraw, ImageFont

from shared.dataset.models import DetectionTarget, ImageViews, TaskRecord

TRUTH = "Ground truth"

TITLES = {"probe": "Probe", "fine-tune": "Fine-tuning"}

OBJECT_RGB = (244, 114, 48)

IGNORED_RGB = (37, 125, 224)

RIGHT_RGB = (10, 172, 35)

WRONG_RGB = (220, 60, 61)

TEXT_RGB = (25, 25, 25)

LINE_HEIGHT = 36

SHOWN_SCORE = 0.5


def drawn_records(records: Sequence[TaskRecord], count: int, seed: int) -> list[int]:
    """Return which records are drawn: of different classes, or holding an object.

    Args:
        records: The test records.
        count: How many are drawn.
        seed: What fixes the draw.

    Returns:
        drawn: Which records, others following only where those run out.
    """
    telling, others, classes = [], [], set()
    for at in named_sample(range(len(records)), len(records), seed, "qualitative"):
        target = records[at].target
        if isinstance(target, DetectionTarget):
            tells = len(target.boxes) > 0
        elif isinstance(target, np.ndarray):
            tells = bool(((target > 0) & (target != IGNORED)).any())
        else:
            tells = target not in classes
            classes.add(target)
        (telling if tells else others).append(at)
    return [*telling, *others][:count]


def grey_panel(values: np.ndarray, measured: np.ndarray) -> Image.Image:
    """Return one observation in grey, ROW_HEIGHT high.

    Args:
        values: The observation. (H, W)
        measured: Whether each pixel holds a measurement. (H, W)

    Returns:
        panel: Its 1st to 99th percentile from black to white, nothing measured black.
    """
    values = np.where(measured, values, np.nan)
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
        panel: The objects and the ignored pixels coloured over the image. (H, W, 3)
    """
    held = np.asarray(
        Image.fromarray(mask.astype(np.uint8)).resize(grey.size, Image.NEAREST)
    )
    panel = np.asarray(grey).astype(np.float32)
    for value, colour in ((1, OBJECT_RGB), (IGNORED, IGNORED_RGB)):
        panel[held == value] = 0.4 * panel[held == value] + 0.6 * np.array(colour)
    return panel.astype(np.uint8)


def boxed_panel(
    grey: Image.Image, boxes: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Return an image with its boxes drawn over it.

    Args:
        grey: The image, ROW_HEIGHT high.
        boxes: Each box's left, top, right and bottom edges in pixels. (N, 4)
        shape: The image's rows and columns of pixels.

    Returns:
        panel: The boxes coloured over the image. (H, W, 3)
    """
    panel = grey.copy()
    draw = ImageDraw.Draw(panel)
    height, width = shape
    for box in boxes * ROW_HEIGHT / np.array([width, height, width, height]):
        draw.rectangle(list(box), outline=OBJECT_RGB, width=3)
    return np.asarray(panel)


def titled_panel(
    panel: np.ndarray, lines: Sequence[tuple[str, tuple[int, int, int] | None]]
) -> np.ndarray:
    """Return a panel under some lines of text, each after a square of its colour.

    Args:
        panel: The panel. (H, W, 3)
        lines: Each line and the colour of its square, None for no square.

    Returns:
        titled: The panel, its lines above it on white. (H', W, 3)
    """
    top = LINE_HEIGHT * (len(lines) + 1)
    image = Image.new("RGB", (panel.shape[1], top + len(panel)), EMPTY_RGB)
    image.paste(Image.fromarray(panel), (0, top))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    for at, (line, colour) in enumerate(lines):
        left, middle = 0, round((at + 1) * LINE_HEIGHT)
        if colour:
            draw.rectangle((0, middle - 9, 18, middle + 9), fill=colour)
            left = 28
        draw.text((left, middle), line, fill=TEXT_RGB, font=font, anchor="lm")
    return np.asarray(image)


def classified_panel(
    record: TaskRecord,
    views: ImageViews,
    names: Sequence[str],
    predictions: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Return one classified image under its class and each protocol's.

    Args:
        record: The image's record.
        views: The image as stored.
        names: Each class's name.
        predictions: The image's class probabilities, keyed by protocol.

    Returns:
        panel: Its observations side by side, the ground the class names outlined,
            under the classes, a right one green and a wrong one red. (H, W, 3)
    """
    panels = []
    for values, measured in zip(views.values, views.measured, strict=True):
        shape = values.shape
        boxes = np.empty((0, 4))
        if record.labelled_m:
            centre = np.array([*shape[::-1], *shape[::-1]]) / 2
            half = record.labelled_m / views.pixel_m / 2
            boxes = (centre + half * np.array([-1, -1, 1, 1]))[None]
        panels.append(boxed_panel(grey_panel(values, measured), boxes, shape))
    lines = [(f"{TRUTH}: {names[record.target]}", None)]
    for protocol, scores in predictions.items():
        found = int(np.argmax(scores))
        right = found == record.target
        lines.append(
            (
                f"{TITLES[protocol]}: {names[found]} ({'right' if right else 'wrong'})",
                RIGHT_RGB if right else WRONG_RGB,
            )
        )
    return titled_panel(np.concatenate(panels, 1), lines)


def object_row(
    record: TaskRecord, views: ImageViews, predictions: Mapping[str, object]
) -> np.ndarray:
    """Return one image under its objects, then under each protocol's.

    Args:
        record: The image's record.
        views: The image as stored.
        predictions: The image's predicted mask or boxes, keyed by protocol.

    Returns:
        row: The panels from left to right, each under its title. (H, W, 3)
    """
    grey = grey_panel(views.values[0], views.measured[0])
    shape = views.values.shape[1:]
    if isinstance(record.target, DetectionTarget):
        panels = {TRUTH: boxed_panel(grey, record.target.boxes, shape)} | {
            TITLES[protocol]: boxed_panel(
                grey, one["boxes"][one["scores"] > SHOWN_SCORE], shape
            )
            for protocol, one in predictions.items()
        }
    else:
        panels = {TRUTH: masked_panel(grey, record.target)} | {
            TITLES[protocol]: masked_panel(grey, one)
            for protocol, one in predictions.items()
        }
    return spaced_row(
        [titled_panel(panel, [(title, None)]) for title, panel in panels.items()]
    )


def task_image(
    task: str,
    records: Sequence[TaskRecord],
    views: Sequence[ImageViews],
    predictions: Mapping[str, Sequence[object]],
) -> DrawnImage:
    """Return some test images with their targets and each protocol's predictions.

    Args:
        task: The task, as Mars-Bench names it.
        records: The drawn images' records.
        views: Each drawn image as stored.
        predictions: Each image's prediction, keyed by protocol.

    Returns:
        image: Classified images side by side under their classes; else a row per
            image, its target then each protocol's prediction over it. (H, W, 3)
        caption: The task, and what the colours stand for.
    """
    by_image = [
        {protocol: held[at] for protocol, held in predictions.items()}
        for at in range(len(records))
    ]
    drawn = list(zip(records, views, by_image, strict=True))
    if isinstance(records[0].target, int):
        panels = [
            classified_panel(record, held, CLASS_NAMES[task], found)
            for record, held, found in drawn
        ]
        legend = "orange: the ground labelled" if records[0].labelled_m else ""
        image = spaced_row(panels)
    else:
        legend = "orange: objects"
        if not isinstance(records[0].target, DetectionTarget):
            legend += ", blue: not scored"
        image = np.concatenate([object_row(*one) for one in drawn])
    return DrawnImage(image, f"{task}; {legend}" if legend else task)
