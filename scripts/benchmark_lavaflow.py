"""Retrieving a logged model's lava flow crops: run here by default, or with --dh."""

from __future__ import annotations

import hydra
from dhub.store import published_build, published_dataset_build
from dhub.submit import (
    benchmark_flags_parser,
    requested_read_workers,
    run_stage,
    stripped_script_flags,
)
from digitalhub_runtime_python import handler
from mars_multisensor_dataset.building.configs import sharad
from mars_multisensor_mae.logs.tracker import console_logger, start_logging
from omegaconf import DictConfig
from utils.models import (
    benchmarked_pretrained_model,
    built_pretrained_model,
    overrides_with_baseline_instruments,
)

from lava_flow.configs.schema import Config
from lava_flow.evaluation.evaluate import evaluate_lavaflow
from lava_flow.logs.retrieval import LAVAFLOW
from shared.configs.load import load_config
from shared.configs.schema import Phase

log = console_logger(__name__)

STAGE = "lavaflow"

PARSER = benchmark_flags_parser(__doc__)


@handler()
def run_lavaflow(
    run_name: str,
    overrides: list[str] | None = None,
    phase: str | None = None,
    baseline: str | None = None,
) -> None:
    """Retrieve a logged model's lava flow crops, logging how early each finds the rest.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked run.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        phase: "finetune" to skip the retrieval, which trains nothing.
        baseline: "random" to retrieve with the MAE as its seed draws it, "momo"
            skipping it, MOMO reading CTX alone.
    """
    config, recorded = load_config(
        Config,
        STAGE,
        run_name,
        overrides_with_baseline_instruments(overrides, baseline),
    )
    settings = config.lavaflow
    name = sharad.LAYOUT.instrument
    if name not in config.model.instruments or phase == Phase.finetune:
        log.info("%s skipped: it reads SHARAD and trains nothing", LAVAFLOW)
        return
    model, device, layout = built_pretrained_model(
        config, published_dataset_build(config, config.dataset.build)
    )
    layout = layout.resized(settings.patchsize)
    run = start_logging(
        recorded, run_name, LAVAFLOW, {"device": str(device), "baseline": baseline}
    )
    log.info("%s of %s on %s", LAVAFLOW, run_name, device)
    pretrained = benchmarked_pretrained_model(
        config, baseline, model, layout, device, run, run_name
    )
    evaluate_lavaflow(
        pretrained.model.eval(),
        published_build(
            config, f"{config.dataset.version}-{settings.build}", "dataset"
        ),
        layout.only([name]),
        settings.batch_size,
        settings.qualitative,
        config.dataset.seed,
        requested_read_workers(config, STAGE),
        device,
        run,
    )
    run.finish()


@hydra.main(config_path="../configs", config_name="lavaflow", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run the lava flow retrieval here or submit it, as its flags ask.

    Args:
        composed: The lava flow sections, overrides applied.
    """
    run_stage(STAGE, run_lavaflow, composed, FLAGS)


if __name__ == "__main__":
    FLAGS = stripped_script_flags(PARSER)
    main()
