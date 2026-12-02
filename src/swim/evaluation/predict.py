"""Predicting SWIM's points of one batch with one model, and with several."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import torch
from mars_multisensor_mae.architecture.models.context import Context

from swim.architecture import BenchmarkModel
from swim.dataset.loader import SwimBatch
from swim.evaluation.metrics import TilePredictions


def predict_ice_consistency(
    model: BenchmarkModel, batch: SwimBatch, context: Context
) -> TilePredictions:
    """Return each tile's prediction by one model, a point the mean of its crops'.

    Args:
        model: The model, on the device.
        batch: The crops, a tile's crops side by side, and the points each predicts.
        context: Every instrument's tokens of the crops, as the model's pretrained
            model hands them.

    Returns:
        predictions: Each tile's prediction of every point and target. (P * P, Z)
    """
    # Each point is the mean of the crops of its tile that predict it
    weights = torch.as_tensor(batch.scored, dtype=torch.float32).unsqueeze(-1)
    crops = {
        tile: [at for at, one in enumerate(batch.tiles) if one == tile]
        for tile in dict.fromkeys(batch.tiles)
    }
    predicted = model.probe(context).float().cpu() * weights
    return {
        tile: (predicted[at].sum(0) / weights[at].sum(0)).numpy()
        for tile, at in crops.items()
    }


def predicted_tiles_by_model(
    models: Mapping[Hashable, BenchmarkModel], batch: SwimBatch, device: torch.device
) -> dict[Hashable, TilePredictions]:
    """Return every model's prediction of each tile of one batch.

    Args:
        models: Each model, on the device, in eval mode.
        batch: The crops, a tile's crops side by side, and the points each predicts.
        device: Where the models run.

    Returns:
        predictions: Each model's prediction of every tile of the batch, keyed as the
            models.
    """
    tokens = {name: one.to(device) for name, one in batch.tokens.items()}
    contexts, predictions = {}, {}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for key, model in models.items():
            # A frozen pretrained model shared by several models is read once
            if id(model.pretrained) not in contexts:
                contexts[id(model.pretrained)] = model.pretrained(tokens)
            predictions[key] = predict_ice_consistency(
                model, batch, contexts[id(model.pretrained)]
            )
    return predictions
