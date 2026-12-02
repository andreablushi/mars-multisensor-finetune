"""Splitting SWIM's labelled tiles by place, and drawing the shares trained on."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from ice_consistency.models import IceLabel
from mars_multisensor_mae.configs.load import named_sample, named_seed
from sklearn.model_selection import StratifiedGroupKFold

SQUARE_DEG = 10.0


def balanced_kfold_tile_split(
    labels: Mapping[str, IceLabel], folds: int, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Return the labelled tiles split by place into training, validation and test.

    Args:
        labels: Each tile's ice at both depths, keyed by the tile.
        folds: How many equal folds the tiles are dealt into, the first testing, the
            second validating and the rest training.
        seed: The run's seed, which fixes the deal.

    Returns:
        training: The training tiles.
        validation: The validation tiles.
        test: The test tiles.
    """
    tiles = sorted(labels)
    squares = [
        (
            math.floor(labels[tile].centre_lat / SQUARE_DEG),
            math.floor(labels[tile].centre_lon / SQUARE_DEG),
        )
        for tile in tiles
    ]
    strata = [(labels[tile].ice_1_5m, labels[tile].ice_5m) for tile in tiles]
    dealt = StratifiedGroupKFold(
        folds, shuffle=True, random_state=named_seed(seed, "benchmark/split")
    ).split(tiles, [str(one) for one in strata], [str(one) for one in squares])
    test, validation, *rest = (held for _, held in dealt)
    return tuple(
        [tiles[at] for at in sorted(held)]
        for held in (np.concatenate(rest), validation, test)
    )


def training_shares(
    training: Sequence[str], counts: Sequence[int], seed: int
) -> dict[str, list[str]]:
    """Return each share of the training tiles, the first tiles of one draw.

    Args:
        training: The training tiles.
        counts: How many tiles each share holds, each trained on alone.
        seed: The run's seed, which fixes the draw.

    Returns:
        shares: Each share's tiles, a larger share holding the smaller, keyed as
            "<count>tiles", the smallest first.

    Raises:
        ValueError: When a share asks for more tiles than the training split holds.
    """
    if too_many := [one for one in counts if one > len(training)]:
        raise ValueError(f"shares {too_many} exceed {len(training)} training tiles")
    drawn = named_sample(training, len(training), seed, "benchmark/fraction")
    return {f"{count}tiles": drawn[:count] for count in sorted(counts)}
