"""One vector per SHARAD crop and pooling, each crop's ground centred on itself."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.architecture.models.context import Pooling
from mars_multisensor_mae.evaluation.models.vectors import TileVectors
from torch.utils.data import DataLoader


def crop_vectors(
    model: CrossSensorMAE, loader: DataLoader, device: torch.device
) -> list[TileVectors]:
    """Return one unit vector per SHARAD crop and pooling, its ground centred on itself.

    Args:
        model: The model, on the device.
        loader: The crops to read, in batches, each read whole, SHARAD alone.
        device: Where the model runs.

    Returns:
        vectors: CLS, GAP and GAP-surface, the mean of each crop's top row of
            patches, their one view SHARAD, rows in the order read.
    """
    crops = []
    rows = defaultdict(list)
    with torch.no_grad():
        for batch, identities in loader:
            crops.extend(identities)
            ((name, tokens),) = batch.items()
            tokens = tokens.to(device)
            present = tokens.present  # (B, K)
            counted = present.unsqueeze(-1).float()  # (B, K, 1)
            ground = tokens.position[..., :2]  # (B, K, 2)
            centre = (ground * counted).sum(1, keepdim=True) / counted.sum(
                1, keepdim=True
            )
            tokens = tokens._replace(
                position=torch.cat([ground - centre, tokens.position[..., 2:]], dim=-1)
            )
            encoded = model.embed_tokens({name: tokens})
            delay = tokens.position[..., 2].masked_fill(~present, torch.inf)  # (B, K)
            surface = present & (delay == delay.min(dim=1, keepdim=True).values)
            pooled = {
                Pooling.CLS: encoded.pooled_tile_vectors(Pooling.CLS),
                Pooling.GAP: encoded.pooled_tile_vectors(Pooling.GAP),
                Pooling.GAP_SURFACE: encoded.pooled_tile_vectors(
                    Pooling.GAP, {name: surface}
                ),
            }
            for pooling, held in pooled.items():
                rows[pooling].append(held[name].cpu().numpy())
    return [
        TileVectors(pooling, crops, {name: np.concatenate(held)}, None)
        for pooling, held in rows.items()
    ]
