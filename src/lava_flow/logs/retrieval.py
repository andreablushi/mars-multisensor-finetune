"""Logging what the lava flow retrieval comes to: its mAP and its drawn queries."""

from __future__ import annotations

from collections.abc import Sequence

import wandb
from mars_multisensor_mae.logs.images.panels import DrawnImage
from mars_multisensor_mae.logs.tracker import RESULTS_STEP
from wandb.sdk.wandb_run import Run

from lava_flow.evaluation.metrics import LavaFlowScore
from shared.configs.paths import OVERALL

LAVAFLOW = "lavaflow"


def log_lavaflow(
    run: Run,
    scores: Sequence[LavaFlowScore],
    images: Sequence[DrawnImage],
) -> None:
    """Log the lava flow retrieval's mAP and the drawn queries beside what they found.

    Args:
        run: The tracked run.
        scores: The reflector queries' mAP per pooling and gallery.
        images: Each drawn query's image and caption, logged as qualitative 1 on.
    """
    run.summary.update(
        {
            f"{LAVAFLOW}/{pooling}/{gallery}/{metric}": value
            for pooling, gallery, metric, value in scores
        }
        | {
            f"{OVERALL}/{LAVAFLOW}": value
            for pooling, gallery, metric, value in scores
            if (pooling, gallery) == ("GAP-surface", "track-out")
        }
    )
    run.log(
        {
            f"{LAVAFLOW}/scores": wandb.Table(
                columns=list(LavaFlowScore._fields),
                data=[list(score) for score in scores],
            ),
            **{
                f"{LAVAFLOW}/qualitative-{at}": wandb.Image(image, caption=caption)
                for at, (image, caption) in enumerate(images, 1)
            },
        },
        step=RESULTS_STEP,
    )
