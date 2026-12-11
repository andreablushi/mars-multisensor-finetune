"""What the heads are trained to make small."""

from __future__ import annotations

from torch import Tensor


def mean_squared_error(
    prediction: Tensor, target: Tensor, spread: Tensor, scored: Tensor
) -> Tensor:
    """Return the mean over targets of each one's squared error, in its spread.

    Args:
        prediction: Every point's prediction of each target. (B, P * P, Z)
        target: SWIM's value there, NaN where a target has none. (B, P * P, Z)
        spread: Each target's standard deviation over the training tiles. (Z,)
        scored: Which points are scored. (B, P * P)

    Returns:
        error: The squared error in spreads, averaged over each target's scored
            points with a value, then over the targets. ()
    """
    valid = scored.unsqueeze(-1) & target.isfinite()  # (B, P * P, Z)
    error = ((prediction.float() - target.nan_to_num()) / spread) ** 2 * valid
    return (error.sum((0, 1)) / valid.sum((0, 1)).clamp(min=1)).mean()
