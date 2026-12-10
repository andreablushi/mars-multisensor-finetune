"""Scoring every protocol's model over a split, and keeping each at its lowest loss."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import NamedTuple

import torch
from mars_multisensor_mae.logs.tracker import console_logger
from torch import Tensor
from torch.utils.data import DataLoader

from mars_bench_ctx.configs.schema import TaskKind
from mars_bench_ctx.dataset.loader import TaskRecord
from mars_bench_ctx.evaluation.metrics import TaskScore, task_scores
from mars_bench_ctx.evaluation.predict import batch_results_by_model
from shared.architecture import BenchmarkModel

log = console_logger(__name__)


class SplitResult(NamedTuple):
    """Every protocol's scores over a split, and its predictions.

    Attributes:
        scores: Each protocol's mean loss and representative score.
        predictions: Each protocol's prediction of every image, by record.
    """

    scores: list[TaskScore]
    predictions: dict[Hashable, dict[int, object]]


def split_result(
    models: Mapping[Hashable, BenchmarkModel],
    loader: DataLoader,
    records: list[TaskRecord],
    kind: TaskKind,
    task: str,
    device: torch.device,
) -> SplitResult:
    """Return each model's mean loss, score and predictions over one split.

    Args:
        models: Each protocol's model, on the device, in eval mode.
        loader: The split in batches, unshuffled and unaugmented.
        records: The split's records, which the batches index.
        kind: What the task asks of an image.
        task: The task, as Mars-Bench names it.
        device: Where the models run.

    Returns:
        result: The scores and the predictions, keyed by protocol.
    """
    losses = dict.fromkeys(models, 0.0)
    predictions = {key: {} for key in models}
    for batch in loader:
        for key, held in batch_results_by_model(models, batch, device).items():
            losses[key] += held.loss
            predictions[key].update(zip(batch.items, held.predictions, strict=True))
    targets = [one.target for one in records]
    return SplitResult(
        [
            score
            for key, held in predictions.items()
            for score in task_scores(
                kind,
                [held[at] for at in range(len(records))],
                targets,
                losses[key] / len(records),
                task,
                key,
            )
        ],
        predictions,
    )


def kept_at_lowest_loss(
    models: Mapping[str, BenchmarkModel],
    scores: list[TaskScore],
    best: Mapping[str, float],
    kept: Mapping[str, dict[str, Tensor]],
    waited: Mapping[str, int],
    epoch: int,
) -> tuple[dict[str, float], dict[str, dict[str, Tensor]], dict[str, int]]:
    """Return each model's lowest validation loss, its weights there and the wait since.

    Args:
        models: Each validated protocol's model.
        scores: The validation's scores of each protocol.
        best: Each protocol's lowest loss so far.
        kept: Each protocol's trained parameters and head buffers at its lowest so far.
        waited: How many passes each protocol has gone without a lower loss.
        epoch: The pass validated after.

    Returns:
        best: Each protocol's lowest loss, this validation included.
        kept: Each protocol's trained parameters and head buffers there, keyed by
            name.
        waited: Each protocol's passes since, 0 when this one is the lowest.
    """
    best, kept, waited = dict(best), dict(kept), dict(waited)
    for protocol, model in models.items():
        (loss,) = (
            one.value
            for one in scores
            if one.protocol == protocol and one.metric == "loss"
        )
        log.info("%s epoch %d validation loss %.4f", protocol, epoch, loss)
        if loss < best[protocol]:
            best[protocol], waited[protocol] = loss, 0
            trained = {
                name for name, one in model.named_parameters() if one.requires_grad
            }
            kept[protocol] = {
                name: one.detach().cpu().clone()
                for name, one in model.state_dict().items()
                if name in trained or name.startswith("probe.")
            }
        else:
            waited[protocol] += 1
    return best, kept, waited
