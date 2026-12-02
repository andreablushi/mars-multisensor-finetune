"""Benchmarking one logged model on SWIM's ice: run here by default, or with dh=true."""

from __future__ import annotations

import hydra
import numpy as np
import torch
from dhub.store import published_dataset_build, published_ice_labels
from dhub.submit import requested_read_workers, run_stage
from digitalhub_runtime_python import handler
from mars_multisensor_mae.configs.load import named_sample
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    log_checkpoint,
    resumed_logging,
    start_logging,
)
from omegaconf import DictConfig
from utils.models import (
    PROTOCOLS,
    benchmarked_pretrained_model,
    built_benchmark_model,
    built_pretrained_model,
    overrides_with_baseline_instruments,
)

from shared.configs.load import load_config
from shared.configs.paths import ARTIFACTS_ROOT
from swim.configs.paths import heads_path
from swim.configs.schema import Config
from swim.dataset.loader import swim_targets_by_tile
from swim.dataset.split import balanced_kfold_tile_split, training_shares
from swim.evaluation import evaluate as evaluation
from swim.finetuning import finetune as finetuning
from swim.logs.benchmark import BENCHMARK, FINETUNE, HEADS

log = console_logger(__name__)

STAGE = "swim"


@handler()
def run_swim(
    run_name: str,
    overrides: list[str] | None = None,
    finetune: bool = False,
    evaluate: bool = False,
    baseline: str | None = None,
) -> None:
    """Fine-tune and evaluate the asked protocols over one logged model, or one phase.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        finetune: Whether to fine-tune and log the heads, both phases when neither
            is asked.
        evaluate: Whether to evaluate the logged heads on the test tiles.
        baseline: Which baseline is benchmarked in place of the logged model,
            "random" keeping the seed's own weights, "momo" MOMO's on CTX alone.

    Raises:
        ValueError: When a qualitative tile falls outside the test split.
    """
    config, recorded = load_config(
        Config,
        STAGE,
        run_name,
        overrides_with_baseline_instruments(overrides, baseline),
    )
    build = published_dataset_build(config, config.swim.build)
    model, device, layout = built_pretrained_model(config, build)
    workers = requested_read_workers(config, STAGE)
    left = [
        one for one in config.model.instruments if one not in config.swim.instruments
    ]
    # A run of some protocols alone is tracked apart, never replacing a full one
    alone = (
        [] if set(config.swim.protocols) == set(PROTOCOLS) else config.swim.protocols
    )
    tracked = (
        run_name
        + "".join(f"-no-{one.lower()}" for one in left)
        + "".join(f"-{one}" for one in alone)
    )
    # Split the labelled tiles of the build by square
    by_tile = build.read_observation_metadata()
    labels = {
        tile: one
        for tile, one in published_ice_labels(config).items()
        if tile in by_tile
    }
    training, validation, test = balanced_kfold_tile_split(
        labels, config.swim.folds, config.dataset.seed
    )
    if leaked := sorted(set(config.swim.evaluation.tiles) - set(test)):
        raise ValueError(f"qualitative tiles outside the test split: {leaked}")
    targets = swim_targets_by_tile(labels)
    spread = np.stack([targets[tile] for tile in training]).std(axis=(0, 1))  # (Z,)
    shares = training_shares(training, config.swim.fractions, config.dataset.seed)
    # Every share is validated on the same first tiles of one draw
    checked = named_sample(
        validation,
        config.swim.validation.sample_size,
        config.dataset.seed,
        "benchmark/validation",
    )

    # Both phases log to one tracked run, which the evaluation alone reopens
    path = heads_path(tracked)
    if finetune or not evaluate:
        run = start_logging(
            recorded, tracked, BENCHMARK, {"device": str(device)}, [FINETUNE]
        )
    else:
        run, path = resumed_logging(
            tracked, [BENCHMARK, FINETUNE], HEADS, ARTIFACTS_ROOT
        )
    log.info("%s of %s on %s", BENCHMARK, tracked, device)
    pretrained = benchmarked_pretrained_model(
        config, baseline, model, layout, device, run, run_name
    )
    # Train every protocol on each share of the training tiles, kept at their best
    if finetune or not evaluate:
        heads = {}
        for share, tiles in shares.items():
            heads[share] = finetuning.finetune(
                built_benchmark_model(config, pretrained, device),
                build,
                tiles,
                checked,
                targets,
                spread,
                layout.only(config.swim.instruments),
                config.dataset.budget,
                config.swim,
                workers,
                config.dataset.seed,
                device,
                run,
                share,
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(heads, path)
        log_checkpoint(run, path, tracked, HEADS)
    # Score the logged heads on the test tiles and draw the qualitative ones
    if evaluate or not finetune:
        heads = torch.load(path, map_location="cpu")
        evaluation.evaluate(
            {
                share: built_benchmark_model(config, pretrained, device, heads[share])
                for share in shares
            },
            build,
            test,
            targets,
            layout,
            config.dataset.budget,
            config.swim,
            config.dataset.seed,
            workers,
            device,
            run,
        )
    run.finish()


@hydra.main(
    config_path="../configs", config_name="scripts/benchmark_swim", version_base="1.3"
)
def main(composed: DictConfig) -> None:
    """Run the SWIM benchmark here or submit it, as the composed switches ask.

    Args:
        composed: The SWIM sections and switches, overrides applied.
    """
    run_stage(STAGE, run_swim, composed)


if __name__ == "__main__":
    main()
