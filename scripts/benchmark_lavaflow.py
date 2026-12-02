"""Retrieving a logged model's lava flow crops: run here by default, or with dh=true."""

from __future__ import annotations

import os

import hydra
from dhub.submit import run_stage
from digitalhub_runtime_python import handler
from mars_multisensor_dataset.building.configs import sharad
from mars_multisensor_mae.architecture.load import cross_sensor_mae_with_logged_weights
from mars_multisensor_mae.evaluation.baselines import RandomBaseline
from mars_multisensor_mae.logs.tracker import console_logger, start_logging
from omegaconf import DictConfig
from utils.models import built_pretrained_model, overrides_with_baseline_instruments

from lava_flow.configs import Config
from lava_flow.evaluation import evaluate_lavaflow
from lava_flow.logs import LAVAFLOW
from shared.configs.load import load_config
from shared.configs.paths import ARTIFACTS_ROOT

if "SLURM_JOB_ID" in os.environ:
    from leonardo.store import published_build, published_dataset_build
    from leonardo.submit import requested_read_workers
else:
    from dhub.store import published_build, published_dataset_build
    from dhub.submit import requested_read_workers

log = console_logger(__name__)

STAGE = "lavaflow"


@handler()
def run_lavaflow(
    run_name: str,
    overrides: list[str] | None = None,
    baseline: str | None = None,
) -> None:
    """Retrieve a logged model's lava flow crops, logging how early each finds the rest.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked run.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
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
    if settings.build is None or name not in config.model.instruments:
        log.info("%s skipped: it needs a build and SHARAD", LAVAFLOW)
        return
    model, device, layout = built_pretrained_model(
        config, published_dataset_build(config, config.dataset.build)
    )
    run = start_logging(
        recorded, run_name, LAVAFLOW, {"device": str(device), "baseline": baseline}
    )
    log.info("%s of %s on %s", LAVAFLOW, run_name, device)
    if baseline != RandomBaseline.name:
        model = cross_sensor_mae_with_logged_weights(
            model, run, run_name, ARTIFACTS_ROOT
        )
    evaluate_lavaflow(
        model.eval(),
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


@hydra.main(
    config_path="../configs",
    config_name="scripts/benchmark_lavaflow",
    version_base="1.3",
)
def main(composed: DictConfig) -> None:
    """Run the lava flow retrieval here or submit it, as the composed switches ask.

    Args:
        composed: The lava flow sections and switches, overrides applied.
    """
    run_stage(STAGE, run_lavaflow, composed)


if __name__ == "__main__":
    main()
