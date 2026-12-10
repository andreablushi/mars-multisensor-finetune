"""Predicting SWIM's points of a batch of whole tiles with several models."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import torch
from mars_multisensor_mae.architecture.models.tokens import Tokens

from shared.architecture import BenchmarkModel
from swim.evaluation.metrics import TilePredictions


def predicted_tiles_by_model(
    models: Mapping[Hashable, BenchmarkModel],
    batch: dict[str, Tokens],
    tiles: Sequence[str],
    device: torch.device,
) -> dict[Hashable, TilePredictions]:
    """Return every model's prediction of each tile of one batch of whole tiles.

    Args:
        models: Each model, on the device, in eval mode.
        batch: Each instrument's patches over the tiles, each tile read whole.
        tiles: The tile of each row of the batch.
        device: Where the models run.

    Returns:
        predictions: Each model's prediction of every point and target of each tile,
            keyed as the models, then by tile. (P * P, Z)
    """
    tokens = {name: one.to(device) for name, one in batch.items()}
    contexts, predictions = {}, {}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for key, model in models.items():
            # A frozen pretrained model shared by several models is read once
            if id(model.pretrained) not in contexts:
                contexts[id(model.pretrained)] = model.pretrained(tokens)
            predicted = model.probe(contexts[id(model.pretrained)]).float().cpu()
            predictions[key] = dict(zip(tiles, predicted.numpy(), strict=True))
    return predictions
