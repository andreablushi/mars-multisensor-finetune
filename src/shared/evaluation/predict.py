"""What every protocol's head makes of a batch, and of a split of images."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from typing import NamedTuple

import torch
from mars_multisensor_mae.architecture.models.tokens import Tokens
from torch.utils.data import DataLoader

from shared.architecture.benchmark_model import BenchmarkModel
from shared.dataset.images import targets_on
from shared.dataset.models import TaskRecord


class SplitResult(NamedTuple):
    """Every protocol's scores over a split, and its predictions.

    Attributes:
        scores: Each protocol's mean loss and its head's metric, keyed by name.
        predictions: Each protocol's prediction of every image, in the split's order.
    """

    scores: dict[str, dict[str, float]]
    predictions: dict[str, list[object]]


def head_outputs_by_model[K: Hashable](
    models: Mapping[K, BenchmarkModel],
    batch: Mapping[str, Tokens],
    device: torch.device,
) -> Iterator[tuple[K, object]]:
    """Yield every model's output over one batch, a frozen pretrained model read once.

    Args:
        models: Each model, on the device, in eval mode.
        batch: Each instrument's patches over the batch.
        device: Where the models run.

    Yields:
        output: The model's key and what its head hands back.
    """
    tokens = {name: one.to(device) for name, one in batch.items()}
    contexts = {}
    for key, model in models.items():
        if id(model.pretrained) not in contexts:
            contexts[id(model.pretrained)] = model.pretrained(tokens)
        yield key, model.probe(contexts[id(model.pretrained)])


def split_result(
    models: Mapping[str, BenchmarkModel],
    loader: DataLoader,
    records: Sequence[TaskRecord],
    device: torch.device,
) -> SplitResult:
    """Return each model's mean loss, score and predictions over one split.

    Args:
        models: Each protocol's model, on the device, in eval mode.
        loader: The split in batches, in its records' order.
        records: The split's records.
        device: Where the models run.

    Returns:
        result: The scores and the predictions, keyed by protocol.
    """
    losses = dict.fromkeys(models, 0.0)
    predictions = {protocol: [] for protocol in models}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for batch in loader:
            targets = targets_on(batch.targets, device)
            for protocol, output in head_outputs_by_model(models, batch.tokens, device):
                head = models[protocol].probe
                losses[protocol] += float(head.loss(output, targets)) * len(targets)
                predictions[protocol] += head.predict(output)
    wanted = [one.target for one in records]
    return SplitResult(
        {
            protocol: {
                "loss": losses[protocol] / len(records),
                model.probe.metric: model.probe.score(predictions[protocol], wanted),
            }
            for protocol, model in models.items()
        },
        predictions,
    )
