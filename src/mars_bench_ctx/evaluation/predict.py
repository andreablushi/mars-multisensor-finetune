"""Every protocol's loss and predictions over one batch, a frozen model read once."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import NamedTuple

import torch

from mars_bench_ctx.dataset.loader import TaskBatch, targets_on
from shared.architecture import BenchmarkModel


class BatchResult(NamedTuple):
    """What one model made of one batch.

    Attributes:
        loss: Its head's loss over the batch, summed over the images.
        predictions: Each image's prediction, as its head gives it.
    """

    loss: float
    predictions: list[object]


def batch_results_by_model(
    models: Mapping[Hashable, BenchmarkModel], batch: TaskBatch, device: torch.device
) -> dict[Hashable, BatchResult]:
    """Return every model's loss and predictions over one batch, without gradients.

    Args:
        models: Each model, on the device, in eval mode.
        batch: The images and their targets.
        device: Where the models run.

    Returns:
        results: Each model's loss and predictions, keyed as the models.
    """
    tokens = {name: one.to(device) for name, one in batch.tokens.items()}
    targets = targets_on(batch.targets, device)
    contexts, results = {}, {}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for key, model in models.items():
            # A frozen pretrained model shared by several models is read once
            if id(model.pretrained) not in contexts:
                contexts[id(model.pretrained)] = model.pretrained(tokens)
            output = model.probe(contexts[id(model.pretrained)])
            results[key] = BatchResult(
                float(model.probe.loss(output, targets)) * len(batch.items),
                model.probe.predict(output),
            )
    return results
