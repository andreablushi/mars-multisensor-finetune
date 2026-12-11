"""Predicting SWIM's points of some whole tiles with several models."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import torch
from torch.utils.data import DataLoader

from shared.architecture.benchmark_model import BenchmarkModel
from shared.evaluation.predict import head_outputs_by_model
from swim.evaluation.metrics import TilePredictions


def predicted_tiles_by_model[K: Hashable](
    models: Mapping[K, BenchmarkModel], loader: DataLoader, device: torch.device
) -> dict[K, TilePredictions]:
    """Return every model's prediction of each tile of one split.

    Args:
        models: Each model, on the device, in eval mode.
        loader: The split, in batches of whole tiles beside their names.
        device: Where the models run.

    Returns:
        predictions: Each model's prediction of every point and target of each tile,
            keyed as the models, then by tile. (P * P, Z)
    """
    predictions = {key: {} for key in models}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for batch, tiles in loader:
            for key, output in head_outputs_by_model(models, batch, device):
                points = output.float().cpu().numpy()
                predictions[key].update(zip(tiles, points, strict=True))
    return predictions
