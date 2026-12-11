"""Keeping every protocol's weights at its best validation."""

from __future__ import annotations

import math
from collections.abc import Mapping

from shared.architecture.benchmark_model import BenchmarkModel


class BestWeights:
    """Each protocol's weights at its best validation so far.

    Attributes:
        fits: Each protocol's best validation, the higher the better.
        weights: Each protocol's trained weights there, keyed by name.
        waited: How many validations each protocol has gone without a better one.
    """

    def __init__(self, protocols: Mapping[str, BenchmarkModel]) -> None:
        """Start with nothing kept.

        Args:
            protocols: Each protocol's model.
        """
        self.fits = dict.fromkeys(protocols, -math.inf)
        self.weights = {}
        self.waited = dict.fromkeys(protocols, 0)

    def keep(
        self, models: Mapping[str, BenchmarkModel], fits: Mapping[str, float]
    ) -> None:
        """Keep the weights of each validated model that beats its best.

        Args:
            models: Each validated protocol's model.
            fits: Each one's validation, the higher the better.
        """
        for protocol, model in models.items():
            if fits[protocol] > self.fits[protocol]:
                self.fits[protocol], self.waited[protocol] = fits[protocol], 0
                self.weights[protocol] = model.trained_weights()
            else:
                self.waited[protocol] += 1
