"""Where the repository keeps what every task reads and writes."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

ENV_PATH = REPO_ROOT / ".env"

CONFIGS_ROOT = REPO_ROOT / "configs"

OUTPUT_ROOT = Path(os.environ.get("MAE_OUTPUT_ROOT", REPO_ROOT))

ARTIFACTS_ROOT = OUTPUT_ROOT / "artifacts"

BENCHMARKS_ROOT = OUTPUT_ROOT / "benchmarks"

LOGGED_CONFIG_FILE = "logged_config.json"


def build_root(build: str, root: str) -> Path:
    """Return where one build of the dataset sits on this machine.

    Args:
        build: The build's name.
        root: The folder holding the builds, relative to the repository or absolute.

    Returns:
        root: The build's folder.
    """
    return REPO_ROOT / root / build


def logged_config_path(run_name: str) -> Path:
    """Return where an offline job reads the config a pretrained run logged.

    Args:
        run_name: What the pretrained run is called.

    Returns:
        path: The config's file, written by the prepare step before the job.
    """
    return ARTIFACTS_ROOT / run_name / LOGGED_CONFIG_FILE
