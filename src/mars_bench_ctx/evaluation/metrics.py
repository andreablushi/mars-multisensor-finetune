"""How well a head's predictions fit a task's targets, and the rows they come to."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import segmentation_models_pytorch as smp
import torch
from sklearn.metrics import f1_score
from torchmetrics.detection import MeanAveragePrecision

from mars_bench_ctx.configs.schema import TaskKind
from mars_bench_ctx.dataset.loader import IGNORED, DetectionTarget, Target

REPRESENTATIVE = {
    TaskKind.classification: "F1",
    TaskKind.segmentation: "IoU",
    TaskKind.detection: "mAP",
}


class TaskScore(NamedTuple):
    """One row of the scores table.

    Attributes:
        task: The task, as Mars-Bench names it.
        protocol: The protocol, of probe and fine-tune.
        metric: The metric's name.
        value: What it came to.
    """

    task: str
    protocol: str
    metric: str
    value: float


def weighted_f1(predictions: Sequence[np.ndarray], targets: Sequence[int]) -> float:
    """Return the F1 of every class weighted by its count, as MOMO scores.

    Args:
        predictions: Each image's class probabilities. (C,)
        targets: Each image's class.

    Returns:
        f1: sklearn's weighted F1 of the most likely classes.
    """
    return float(
        f1_score(
            targets, np.argmax(predictions, -1), average="weighted", zero_division=0
        )
    )


def foreground_iou(
    predictions: Sequence[np.ndarray], targets: Sequence[np.ndarray]
) -> float:
    """Return the foreground IoU image by image, averaged, as MOMO scores.

    Args:
        predictions: Each image's class of every pixel. (H, W)
        targets: Each image's class of every pixel, IGNORED where none is scored. (H, W)

    Returns:
        iou: The mean over images of smp's binary IoU, 1 for an image empty in both,
            an ignored pixel counted as background in both.
    """
    return float(
        np.nanmean(
            [
                smp.metrics.iou_score(
                    *smp.metrics.get_stats(
                        torch.as_tensor(
                            np.where(target == IGNORED, 0, predicted), dtype=torch.int64
                        )[None, None],
                        torch.as_tensor(
                            np.where(target == IGNORED, 0, target), dtype=torch.int64
                        )[None, None],
                        mode="binary",
                    ),
                    reduction="micro-imagewise",
                ).item()
                for predicted, target in zip(predictions, targets, strict=True)
            ]
        )
    )


def mean_average_precision(
    predictions: Sequence[dict[str, np.ndarray]], targets: Sequence[DetectionTarget]
) -> float:
    """Return COCO's mean average precision, as Mars-Bench scores, crowd boxes spared.

    Args:
        predictions: Each image's boxes in pixels, scores and categories from 1.
        targets: Each image's objects.

    Returns:
        map: torchmetrics' mAP over IoU thresholds 0.5 to 0.95.
    """
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.update(
        [
            {key: torch.as_tensor(one) for key, one in held.items()}
            for held in predictions
        ],
        [
            {
                "boxes": torch.as_tensor(target.boxes),
                "labels": torch.as_tensor(target.labels),
                "iscrowd": torch.as_tensor(target.crowd, dtype=torch.int64),
            }
            for target in targets
        ],
    )
    return float(metric.compute()["map"])


def task_scores(
    kind: TaskKind,
    predictions: Sequence[object],
    targets: Sequence[Target],
    loss: float,
    task: str,
    protocol: str,
) -> list[TaskScore]:
    """Return one protocol's loss and representative score over a split.

    Args:
        kind: What the task asks of an image.
        predictions: Each image's prediction, as its head gives it.
        targets: Each image's target.
        loss: The head's mean loss over the split.
        task: The task, as Mars-Bench names it.
        protocol: The protocol.

    Returns:
        scores: The loss, and the weighted F1, the foreground IoU or the mAP.
    """
    measure = {
        TaskKind.classification: weighted_f1,
        TaskKind.segmentation: foreground_iou,
        TaskKind.detection: mean_average_precision,
    }[kind]
    return [
        TaskScore(task, protocol, "loss", loss),
        TaskScore(task, protocol, REPRESENTATIVE[kind], measure(predictions, targets)),
    ]
