"""Flipping and turning a training image and its target at random."""

from __future__ import annotations

import random

import numpy as np

from shared.dataset.models import DetectionTarget, ImageViews, Target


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
