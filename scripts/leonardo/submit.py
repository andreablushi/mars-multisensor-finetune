"""Submitting on Leonardo: a job's tile readers, and what a login node fetches first."""

from __future__ import annotations

import json
import os
import sys

from hydra import compose, initialize_config_dir
from mars_multisensor_mae.logs.tracker import downloaded_artifact

from shared.configs.load import logged_pretrained_config
from shared.configs.paths import ARTIFACTS_ROOT, CONFIGS_ROOT, logged_config_path
from shared.configs.schema import PretrainedConfig


def requested_read_workers(config: PretrainedConfig, stage: str) -> int:
    """Return how many processes read tiles beside a stage in a SLURM job.

    Args:
        config: The run's config.
        stage: Which stage.

    Returns:
        workers: Twice the cores SLURM gave the job.
    """
    return 2 * int(os.environ["SLURM_CPUS_PER_TASK"])


if __name__ == "__main__":
    with initialize_config_dir(str(CONFIGS_ROOT), version_base="1.3"):
        composed = compose(f"scripts/{sys.argv[1]}", overrides=sys.argv[2:])
    if composed.baseline == "momo":
        sys.exit("momo is benchmarked on DigitalHub: a job here cannot fetch it")
    path = logged_config_path(composed.run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(logged_pretrained_config(composed.run_name)))
    if composed.baseline is None:
        downloaded_artifact(composed.run_name, ARTIFACTS_ROOT, "model")
