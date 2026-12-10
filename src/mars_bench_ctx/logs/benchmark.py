"""Logging what one Mars-Bench resolution comes to: steps, scores and drawn images."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import wandb
from mars_multisensor_mae.logs.images.panels import DrawnImage
from mars_multisensor_mae.logs.tracker import RESULTS_STEP
from wandb.sdk.wandb_run import Run

from mars_bench_ctx.configs.schema import Resolution
from mars_bench_ctx.evaluation.metrics import TaskScore
from shared.configs.paths import OVERALL

BENCHMARK = "mars-bench"

OVERALL_PROTOCOL = "fine-tune"

HEADS = "heads"


def benchmark_stage(resolution: Resolution) -> str:
    """Return the job type one resolution's benchmark is tracked as.

    Args:
        resolution: The resolution.

    Returns:
        stage: mars-bench-finer or mars-bench-coarser, its metrics' prefix too.
    """
    return f"{BENCHMARK}-{resolution}"


def finetune_stage(resolution: Resolution) -> str:
    """Return the job type one resolution's fine-tuning alone is tracked as.

    Args:
        resolution: The resolution.

    Returns:
        stage: The benchmark's job type, then -finetune.
    """
    return f"{benchmark_stage(resolution)}-finetune"


def log_step(
    run: Run, prefix: str, task: str, step: int, losses: Mapping[str, float]
) -> None:
    """Log one training step of a task, every protocol's loss against its step.

    Args:
        run: The tracked run.
        prefix: The resolution's job type.
        task: The task.
        step: Which step of the task it is, from 1.
        losses: The training loss, keyed by protocol.
    """
    run.define_metric(f"{prefix}/{task}/*", step_metric=f"{prefix}/{task}/step")
    run.log(
        {f"{prefix}/{task}/step": step}
        | {
            f"{prefix}/{task}/{protocol}/train/loss": one
            for protocol, one in losses.items()
        }
    )


def log_validation(
    run: Run, prefix: str, step: int, scores: Sequence[TaskScore]
) -> None:
    """Log one validation of a task, every protocol's scores against its step.

    Args:
        run: The tracked run.
        prefix: The resolution's job type.
        step: The task's step validated at.
        scores: Each protocol's validation loss and representative score.
    """
    run.log(
        {f"{prefix}/{scores[0].task}/step": step}
        | {
            f"{prefix}/{task}/{protocol}/validation/{metric}": value
            for task, protocol, metric, value in scores
        }
    )


def log_benchmark(
    run: Run,
    prefix: str,
    scores: Sequence[TaskScore],
    images: Sequence[DrawnImage],
) -> None:
    """Log every task's test scores and drawn images at one step for every run.

    The fine-tuned representative score of each task is also the run's column of
    the overall table, benchmark/overall/<prefix>/<task>.

    Args:
        run: The tracked run.
        prefix: The resolution's job type.
        scores: Each task's and protocol's test loss and representative score.
        images: Each task's drawn images, in the tasks' order.
    """
    run.summary.update(
        {
            f"{prefix}/{task}/{protocol}/test/{metric}": value
            for task, protocol, metric, value in scores
        }
        | {
            f"{OVERALL}/{prefix}/{task}": value
            for task, protocol, metric, value in scores
            if protocol == OVERALL_PROTOCOL and metric != "loss"
        }
    )
    run.log(
        {
            f"{prefix}/scores": wandb.Table(
                columns=["task", "protocol", "metric", "value"],
                data=[list(row) for row in scores],
            ),
            **{
                f"{prefix}/qualitative-{at}": wandb.Image(image, caption=caption)
                for at, (image, caption) in enumerate(images, 1)
            },
        },
        step=max(RESULTS_STEP, run.step),
    )
