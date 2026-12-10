"""Splitting labelled places into training, validation and test, groups dealt whole."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

import numpy as np
from mars_multisensor_mae.configs.load import named_seed
from sklearn.model_selection import StratifiedGroupKFold

SQUARE_DEG = 10.0


def square_of(centre_lat: float, centre_lon: float) -> tuple[int, int]:
    """Return the square of SQUARE_DEG degrees a place's centre lies in.

    Args:
        centre_lat: The latitude of the centre, in degrees.
        centre_lon: The longitude of the centre, in degrees.

    Returns:
        square: Its row and column of squares.
    """
    return math.floor(centre_lat / SQUARE_DEG), math.floor(centre_lon / SQUARE_DEG)


def balanced_kfold_split(
    names: Sequence[str],
    strata: Sequence[Hashable],
    groups: Sequence[Hashable],
    folds: int,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Return some places split into training, validation and test, groups whole.

    Args:
        names: The places, in a fixed order.
        strata: What each place's folds are balanced on.
        groups: What each place is dealt with, a group never split.
        folds: How many equal folds the places are dealt into, the first testing, the
            second validating and the rest training.
        seed: The run's seed, which fixes the deal.

    Returns:
        training: The training places.
        validation: The validation places.
        test: The test places.
    """
    dealt = StratifiedGroupKFold(
        folds, shuffle=True, random_state=named_seed(seed, "benchmark/split")
    ).split(names, [str(one) for one in strata], [str(one) for one in groups])
    test, validation, *rest = (held for _, held in dealt)
    return tuple(
        [names[at] for at in sorted(held)]
        for held in (np.concatenate(rest), validation, test)
    )
