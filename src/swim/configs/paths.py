"""Where the SWIM benchmark writes its trained heads."""

from __future__ import annotations

from pathlib import Path

from shared.configs.paths import BENCHMARKS_ROOT

HEADS_FILE = "heads.pt"


def heads_path(run_name: str) -> Path:
    """Return where a run's fine-tuned benchmark heads are written on this machine.

    Args:
        run_name: What the run is called.

    Returns:
        path: The heads' file.
    """
    return BENCHMARKS_ROOT / run_name / HEADS_FILE
