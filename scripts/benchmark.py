"""Benchmarking one logged model on every task: run here by default, or with --dh."""

from __future__ import annotations

import hydra
from benchmark_lavaflow import run_lavaflow
from benchmark_mars_bench_6m import run_mars_bench_6m
from benchmark_mars_bench_48m import run_mars_bench_48m
from benchmark_swim import run_swim
from dhub.submit import benchmark_flags_parser, run_stage, stripped_script_flags
from digitalhub_runtime_python import handler
from omegaconf import DictConfig

STAGE = "benchmark"

PARSER = benchmark_flags_parser(__doc__, tasks=True, protocols=True)

TASKS = ("swim", "lavaflow", "mars_bench_6m", "mars_bench_48m")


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
    phase: str | None = None,
    baseline: str | None = None,
    tasks: list[str] | None = None,
    protocols: list[str] | None = None,
) -> None:
    """Benchmark one logged model on SWIM's ice, its lava flow crops, then Mars-Bench.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        phase: "finetune" or "evaluate" to run that one alone, both when None.
        baseline: Which baseline is benchmarked in place of the logged model.
        tasks: The Mars-Bench tasks run, all when None.
        protocols: The protocols SWIM and Mars-Bench run, both when None.
    """
    held = overrides or []
    run_swim.__wrapped__(
        run_name, task_overrides(held, "swim"), phase, baseline, protocols
    )
    run_lavaflow.__wrapped__(
        run_name, task_overrides(held, "lavaflow"), phase, baseline
    )
    for run_mars_bench, stage in (
        (run_mars_bench_6m, "mars_bench_6m"),
        (run_mars_bench_48m, "mars_bench_48m"),
    ):
        run_mars_bench.__wrapped__(
            run_name,
            task_overrides(held, stage),
            phase,
            baseline,
            tasks,
            protocols,
        )


@hydra.main(config_path="../configs", config_name="benchmark", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run every task here or submit them as one job, as its flags ask.

    Args:
        composed: Every task's sections, overrides applied.
    """
    run_stage(STAGE, run_benchmark, composed, FLAGS)


if __name__ == "__main__":
    FLAGS = stripped_script_flags(PARSER)
    main()
