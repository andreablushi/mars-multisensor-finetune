"""Benchmarking one logged model on every task: run here by default, or with dh=true."""

from __future__ import annotations

import hydra
from benchmark_lavaflow import run_lavaflow
from benchmark_mars_bench import run_mars_bench
from benchmark_swim import run_swim
from dhub.submit import run_stage
from digitalhub_runtime_python import handler
from omegaconf import DictConfig

STAGE = "benchmark"

TASKS = ("swim", "lavaflow", "mars_bench")


def task_overrides(overrides: list[str], task: str) -> list[str]:
    """Return the overrides one task reads, every other task's section left out.

    Args:
        overrides: The overrides of every task.
        task: The task, as its config section is named.

    Returns:
        overrides: The overrides of the shared sections and of the task's own.
    """
    others = tuple(f"{one}." for one in TASKS if one != task)
    return [one for one in overrides if not one.lstrip("+~").startswith(others)]


@handler()
def run_benchmark(
    run_name: str,
    overrides: list[str] | None = None,
    finetune: bool = False,
    evaluate: bool = False,
    baseline: str | None = None,
    resolution: str | None = None,
) -> None:
    """Benchmark one logged model on SWIM's ice, its lava flow crops, then Mars-Bench.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        finetune: Whether to fine-tune and log the SWIM and Mars-Bench heads alone.
        evaluate: Whether to evaluate the logged SWIM and Mars-Bench heads alone.
        baseline: Which baseline is benchmarked in place of the logged model.
        resolution: The Mars-Bench resolution benchmarked, both when None.
    """
    held = overrides or []
    run_swim.__wrapped__(
        run_name, task_overrides(held, "swim"), finetune, evaluate, baseline
    )
    run_lavaflow.__wrapped__(run_name, task_overrides(held, "lavaflow"), baseline)
    run_mars_bench.__wrapped__(
        run_name,
        task_overrides(held, "mars_bench"),
        finetune,
        evaluate,
        baseline,
        resolution,
    )


@hydra.main(config_path="../configs", config_name="benchmark", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run every task here or submit them as one job, as the composed switches ask.

    Args:
        composed: Every task's sections and switches, overrides applied.
    """
    run_stage(STAGE, run_benchmark, composed)


if __name__ == "__main__":
    main()
