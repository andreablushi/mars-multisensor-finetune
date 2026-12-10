"""Laying a model's tokens back on their image's grid of patches."""

from __future__ import annotations

import torch
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor


def token_grid(context: Context, patch_m: float) -> tuple[Tensor, Tensor]:
    """Return each image's tokens on its grid of patches, by where each patch sits.

    Args:
        context: The tokens of one observation per image, without their CLS.
        patch_m: The ground side of one patch, in metres.

    Returns:
        grid: Each token at its patch, zero where an image holds none, rows from the
            north. (B, D, H, W)
        sides: Each image's rows and columns of patches. (B, 2)
    """
    readable = context.readable  # (B, S)
    east, north = context.position[..., 0], context.position[..., 1]
    west = east.masked_fill(~readable, torch.inf).amin(1, keepdim=True)
    top = north.masked_fill(~readable, -torch.inf).amax(1, keepdim=True)
    row = ((top - north) / patch_m).round().long().clamp(min=0)  # (B, S)
    column = ((east - west) / patch_m).round().long().clamp(min=0)  # (B, S)
    row, column = row * readable, column * readable
    sides = torch.stack([row.amax(1), column.amax(1)], -1) + 1  # (B, 2)
    height, width = (int(one) for one in sides.amax(0))
    batch, _, dim = context.tokens.shape
    grid = context.tokens.new_zeros(batch, height, width, dim)
    image = torch.arange(batch, device=row.device).unsqueeze(1).expand_as(row)
    grid[image[readable], row[readable], column[readable]] = context.tokens[readable]
    return grid.permute(0, 3, 1, 2), sides
