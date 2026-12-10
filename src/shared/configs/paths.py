"""Where the repository keeps what every task reads and writes."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

ENV_PATH = REPO_ROOT / ".env"

CONFIGS_ROOT = REPO_ROOT / "configs"

ARTIFACTS_ROOT = REPO_ROOT / "artifacts"

BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"

OVERALL = "benchmark/overall"


def build_root(build: str, root: str) -> Path:
    """Return where one build of the dataset sits on this machine.

    Args:
        build: The build's name.
        root: The folder holding the builds, relative to the repository or absolute.

    Returns:
        root: The build's folder.
    """
    return REPO_ROOT / root / build


def heads_path(run_name: str, kind: str = "heads") -> Path:
    """Return where a run's trained benchmark heads are written on this machine.

    Args:
        run_name: What the run is called.
        kind: What the heads are logged as, which names their file.

    Returns:
        path: The heads' file.
    """
    return BENCHMARKS_ROOT / run_name / f"{kind}.pt"
