"""Submitting on Leonardo: a job's tile readers, and what a login node fetches first."""

from __future__ import annotations

import argparse
import json
import os

from mars_multisensor_mae.evaluation.baselines import RandomBaseline
from mars_multisensor_mae.logs.tracker import downloaded_artifact

from configs.load import logged_pretrained_config
from configs.paths import ARTIFACTS_ROOT, logged_config_path
from configs.schema import Config


def requested_read_workers(config: Config, stage: str) -> int:
    """Return how many processes read tiles beside a stage in a SLURM job.

    Args:
        config: The run's config.
        stage: Which stage.

    Returns:
        workers: Twice the cores SLURM gave the job.
    """
    return 2 * int(os.environ["SLURM_CPUS_PER_TASK"])


if __name__ == "__main__":
    parsed = argparse.ArgumentParser(
        description="Download the config and the model an offline benchmark reads."
    )
    parsed.add_argument("run_name", help="what the benchmarked run is called")
    parsed.add_argument(
        "--baseline", choices=[RandomBaseline.name], help="the baseline benchmarked"
    )
    arguments, _ = parsed.parse_known_intermixed_args()
    run_name = arguments.run_name
    path = logged_config_path(run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(logged_pretrained_config(run_name)))
    if arguments.baseline is None:
        downloaded_artifact(run_name, ARTIFACTS_ROOT, "model")
