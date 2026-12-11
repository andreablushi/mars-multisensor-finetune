"""Logging what one benchmark comes to: its steps, its scores, its drawn images."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import wandb
from mars_multisensor_mae.logs.images.panels import DrawnImage
from mars_multisensor_mae.logs.tracker import RESULTS_STEP
from wandb.sdk.wandb_run import Run


class Score(NamedTuple):
    """One row of a benchmark's scores table.

    Attributes:
        labels: What was scored, keyed by the table's columns, such as the protocol.
        metric: The metric's name.
        value: What it came to.
    """

    labels: dict[str, str]
    metric: str
    value: float


def keyed_scores(scores: Sequence[Score], key: str) -> dict[str, float]:
    """Return some scores keyed as W&B logs them.

    Args:
        scores: The scores.
        key: The key, each label and the metric in braces.

    Returns:
        keyed: Each score's value.
    """
    return {key.format(**one.labels, metric=one.metric): one.value for one in scores}


def log_step(run: Run, prefix: str, step: int, terms: Mapping[str, float]) -> None:
    """Log some terms under a prefix against its own step.

    Args:
        run: The tracked run.
        prefix: What the terms are logged under.
        step: Which step of the training it is, from 1.
        terms: The terms, keyed by name.
    """
    run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/step")
    run.log(
        {f"{prefix}/step": step}
        | {f"{prefix}/{name}": value for name, value in terms.items()}
    )


def log_results(
    run: Run,
    prefix: str,
    key: str,
    scores: Sequence[Score],
    images: Mapping[str | int, DrawnImage],
) -> None:
    """Log a benchmark's test scores and drawn images at one step for every run.

    Args:
        run: The tracked run.
        prefix: What the benchmark is logged under.
        key: The key of each score, each label and the metric in braces.
        scores: The test scores, all under the same labels.
        images: Each drawn image and its caption, by the name it is logged under.
    """
    run.summary.update(keyed_scores(scores, key))
    run.log(
        {
            f"{prefix}/scores": wandb.Table(
                columns=[*scores[0].labels, "metric", "value"],
                data=[[*one.labels.values(), one.metric, one.value] for one in scores],
            ),
            **{
                f"{prefix}/qualitative-{name}": wandb.Image(image, caption=caption)
                for name, (image, caption) in images.items()
            },
        },
        step=max(RESULTS_STEP, run.step),
    )
