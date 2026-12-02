"""How early each reflector crop retrieves the others, and the rows it comes to."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from lavaflow.configs import REFLECTOR
from mars_multisensor_mae.evaluation.metrics import retrieval_metrics


class LavaFlowScore(NamedTuple):
    """One row of the lava flow scores table.

    Attributes:
        pooling: How the tokens were pooled, "CLS", "GAP" or "GAP-surface".
        gallery: What the gallery leaves out, "track-out" or "tile-out".
        metric: The metric's name, "mAP".
        value: What it came to.
    """

    pooling: str
    gallery: str
    metric: str
    value: float


def lavaflow_scores(
    neighbours: Mapping[str, np.ndarray],
    verdicts: np.ndarray,
    galleries: Mapping[str, np.ndarray],
) -> list[LavaFlowScore]:
    """Return the reflector queries' mAP for each pooling and gallery.

    Args:
        neighbours: Every crop's others, nearest first, keyed by pooling. (N, N)
        verdicts: What the review saw in each crop. (N,)
        galleries: Which crops each query's gallery leaves out, keyed by gallery.
            (N, N)

    Returns:
        scores: The mean of the reflector queries' average precision, by pooling
            and gallery.
    """
    queried = verdicts == REFLECTOR  # (N,)
    return [
        LavaFlowScore(
            pooling,
            gallery,
            "mAP",
            float(retrieval_metrics(held, verdicts, hidden)["mAP"][queried].mean()),
        )
        for pooling, held in neighbours.items()
        for gallery, hidden in galleries.items()
    ]
