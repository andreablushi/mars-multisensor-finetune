"""Reading the SHARAD crops of buried lava flows a build holds."""

from __future__ import annotations

from lavaflow.analysis.artifacts import read_lavaflow_labels
from lavaflow.configs import LAVAFLOW_LABELS_NAME
from lavaflow.models import LavaFlowLabel
from mars_multisensor_mae.dataset.store import DatasetBuild


def read_lavaflow_crops(build: DatasetBuild) -> list[LavaFlowLabel]:
    """Return every SHARAD crop of a lava flow build, with the review's verdict.

    Args:
        build: The lava flow build.

    Returns:
        crops: Every crop the build holds, a track over a tile, as written.
    """
    return read_lavaflow_labels(build.local_root(LAVAFLOW_LABELS_NAME))
