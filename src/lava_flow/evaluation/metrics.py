"""How early each reflector crop retrieves the others, and the rows it comes to."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from lavaflow.configs import REFLECTOR
from mars_multisensor_mae.evaluation.metrics import retrieval_metrics

from shared.logs.benchmark import Score


def lavaflow_scores(
    neighbours: Mapping[str, np.ndarray],
    verdicts: np.ndarray,
    galleries: Mapping[str, np.ndarray],
) -> list[Score]:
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
        Score(
            {"pooling": pooling, "gallery": gallery},
            "mAP",
            float(retrieval_metrics(held, verdicts, hidden)["mAP"][queried].mean()),
        )
        for pooling, held in neighbours.items()
        for gallery, hidden in galleries.items()
    ]
