"""Drawing the shares of the training tiles the heads are trained on."""

from __future__ import annotations

from collections.abc import Sequence

from mars_multisensor_mae.configs.load import named_sample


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
