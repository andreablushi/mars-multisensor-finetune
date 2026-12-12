"""Benchmarking one logged model on Mars-Bench at 6 m, here or with --dh."""

from __future__ import annotations

import hydra
from dhub.submit import benchmark_flags_parser, run_stage, stripped_script_flags
from digitalhub_runtime_python import handler
from mars_bench.finer.configs import FINER_ROOT
from omegaconf import DictConfig
from utils.mars_bench import run_mars_bench_tasks
from utils.models import overrides_with_baseline_instruments

from mars_bench_tasks.architecture.load import task_head_builder
from mars_bench_tasks.configs.schema import FinerConfig
from mars_bench_tasks.dataset.loader import read_task_data
from shared.configs.load import load_config

STAGE = "mars_bench_6m"

PARSER = benchmark_flags_parser(__doc__, tasks=True, protocols=True)

TASKS = (
    "domars16k",
    "change_cls_ctx",
    "conequest_seg",
    "mmls",
    "conequest_det",
    "dust_devil_det",
)


@handler()
def run_mars_bench_6m(
    run_name: str,
    overrides: list[str] | None = None,
    phase: str | None = None,
    baseline: str | None = None,
    tasks: list[str] | None = None,
    protocols: list[str] | None = None,
) -> None:
    """Fine-tune and evaluate the asked protocols on each asked 6 m task, or one phase.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        phase: "finetune" to train and log the heads alone, "evaluate" to score the
            logged ones alone, both when None.
        baseline: Which baseline is benchmarked in place of the logged model,
            "random" keeping the seed's own weights, "momo" MOMO's on CTX alone.
        tasks: The tasks run, all when None.
        protocols: The protocols run, "probe" or "fine-tune", both when None.
    """
    config, recorded = load_config(
        FinerConfig,
        STAGE,
        run_name,
        overrides_with_baseline_instruments(overrides, baseline),
    )
    run_mars_bench_tasks(
        config,
        recorded,
        STAGE,
        FINER_ROOT.name,
        TASKS,
        read_task_data,
        task_head_builder,
        run_name,
        phase,
        baseline,
        tasks,
        protocols,
    )


@hydra.main(config_path="../configs", config_name="mars_bench_6m", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run the 6 m benchmark here or submit it, as its flags ask.

    Args:
        composed: The 6 m section, overrides applied.
    """
    run_stage(STAGE, run_mars_bench_6m, composed, FLAGS)


if __name__ == "__main__":
    FLAGS = stripped_script_flags(PARSER)
    main()
