"""Running one stage as a platform job, the repository's requirements installed."""

from __future__ import annotations

import importlib
import subprocess
import sys

from digitalhub_runtime_python.utils.inputs import compose_inputs

UV = "/opt/nuclio/uv/uv"

HANDLERS = {
    "swim": "scripts.benchmark_swim:run_swim",
    "lavaflow": "scripts.benchmark_lavaflow:run_lavaflow",
    "mars_bench_6m": "scripts.benchmark_mars_bench_6m:run_mars_bench_6m",
    "mars_bench_48m": "scripts.benchmark_mars_bench_48m:run_mars_bench_48m",
    "benchmark": "scripts.benchmark:run_benchmark",
}


def job_parameters(stage: str, arguments: dict, requirements: list[str]) -> None:
    """Name what the platform hands a job, for its runtime to compose.

    Args:
        stage: Which stage, naming its handler.
        arguments: What the stage's handler is called with.
        requirements: The repository's pinned requirements.
    """


def run_installed_stage(
    project_name: str,
    run_key: str,
    stage: str,
    arguments: dict,
    requirements: list[str],
) -> dict:
    """Return the outputs of one stage's handler, the requirements installed first.

    Args:
        project_name: The project, as the runtime hands a handler.
        run_key: The run, as the runtime hands a handler.
        stage: Which stage, naming its handler.
        arguments: What the stage's handler is called with.
        requirements: The repository's pinned requirements.

    Returns:
        outputs: What the stage's handler logged, for the run's status.
    """
    subprocess.run(
        [UV, "pip", "install", "--python", sys.executable, *requirements], check=True
    )
    module, name = HANDLERS[stage].split(":")
    stage_handler = getattr(importlib.import_module(module), name)
    composed = compose_inputs({}, arguments, False, stage_handler, project_name)
    return stage_handler(project_name, run_key, **composed)


run_installed_stage.__wrapped__ = job_parameters
