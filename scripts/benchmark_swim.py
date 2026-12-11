"""Benchmarking one logged model on SWIM's ice: run here by default, or with dh=true."""

from __future__ import annotations

from functools import partial

import hydra
import numpy as np
import torch
from dhub.store import published_dataset_build, published_ice_labels
from dhub.submit import requested_read_workers, run_stage
from digitalhub_runtime_python import handler
from ice_consistency.split import ice_tile_split
from mars_multisensor_mae.configs.load import named_sample, named_seed
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    log_checkpoint,
    resumed_logging,
    start_logging,
)
from omegaconf import DictConfig
from utils.models import (
    benchmarked_pretrained_model,
    built_pretrained_model,
    overrides_with_baseline_instruments,
    protocols_suffix,
)

from shared.architecture.components.attentive_probe import AttentiveProbe
from shared.architecture.load import built_benchmark_models
from shared.configs.load import load_config
from shared.configs.paths import ARTIFACTS_ROOT, heads_path
from shared.configs.schema import Phase
from shared.dataset.models import SPLIT
from swim.configs.schema import Config
from swim.dataset.loader import SWIM_POINTS, TARGETS, swim_targets_by_tile
from swim.dataset.split import training_shares
from swim.evaluation import evaluate as evaluation
from swim.finetuning import finetune as finetuning
from swim.logs.benchmark import BENCHMARK, HEADS, PROTOCOLS

log = console_logger(__name__)

STAGE = "swim"


@handler()
def run_swim(
    run_name: str,
    overrides: list[str] | None = None,
    phase: str | None = None,
    baseline: str | None = None,
    protocols: list[str] | None = None,
) -> None:
    """Fine-tune and evaluate the asked protocols over one logged model, or one phase.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        phase: "finetune" to train and log the heads alone, "evaluate" to score the
            logged ones alone, both when None.
        baseline: Which baseline is benchmarked in place of the logged model,
            "random" keeping the seed's own weights, "momo" MOMO's on CTX alone.
        protocols: The protocols run, "probe" or "fine-tune", both when None.

    Raises:
        ValueError: When a qualitative tile falls outside the test split.
    """
    phases = [Phase(phase)] if phase else list(Phase)
    config, recorded = load_config(
        Config,
        STAGE,
        run_name,
        overrides_with_baseline_instruments(overrides, baseline),
    )
    build = published_dataset_build(config, config.swim.build)
    model, device, layout = built_pretrained_model(config, build)
    layout = layout.resized(config.swim.patchsize)
    workers = requested_read_workers(config, STAGE)
    asked = [PROTOCOLS[one] for one in protocols or PROTOCOLS]
    # A run of some protocols alone is tracked apart, never replacing a full one
    tracked = run_name + protocols_suffix(asked)
    # Split the labelled tiles of the build by square
    by_tile = build.read_observation_metadata()
    labels = {
        tile: one
        for tile, one in published_ice_labels(config).items()
        if tile in by_tile
    }
    training, validation, test = ice_tile_split(
        labels, config.swim.folds, named_seed(config.dataset.seed, SPLIT)
    )
    if leaked := sorted(set(config.swim.evaluation.tiles) - set(test)):
        raise ValueError(f"qualitative tiles outside the test split: {leaked}")
    targets = swim_targets_by_tile(labels)
    spread = np.nanstd(np.stack([targets[tile] for tile in training]), axis=(0, 1))
    shares = training_shares(training, config.swim.shares, config.dataset.seed)
    # Every share is validated on the same first tiles of one draw
    checked = named_sample(
        validation,
        config.swim.validation.sample_size,
        config.dataset.seed,
        "benchmark/validation",
    )

    # Both phases log to one tracked run, which the evaluation alone reopens
    path = heads_path(tracked)
    if Phase.finetune in phases:
        run = start_logging(recorded, tracked, BENCHMARK, {"device": str(device)})
    else:
        run, path = resumed_logging(tracked, [BENCHMARK], HEADS, ARTIFACTS_ROOT)
    log.info("%s of %s on %s", BENCHMARK, tracked, device)
    pretrained = benchmarked_pretrained_model(
        config, baseline, model, layout, device, run, run_name
    )
    built = partial(
        built_benchmark_models,
        asked,
        pretrained,
        partial(
            AttentiveProbe,
            config.model.encoder_dim,
            config.model.encoder_heads,
            config.swim.probe.depth,
            len(TARGETS),
            torch.as_tensor(SWIM_POINTS),
        ),
        config.training.seed,
        device,
    )
    # Train every protocol on each share of the training tiles, kept at their best
    if Phase.finetune in phases:
        heads = {}
        for share, tiles in shares.items():
            heads[share] = finetuning.finetune(
                built(),
                build,
                tiles,
                checked,
                targets,
                spread,
                layout,
                config.dataset.budget,
                config.dataset.budget_scale,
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
    if Phase.evaluate in phases:
        heads = torch.load(path, map_location="cpu")
        evaluation.evaluate(
            {share: built(heads[share]) for share in shares},
            build,
            test,
            targets,
            layout,
            config.swim,
            config.dataset.seed,
            workers,
            device,
            run,
        )
    run.finish()


@hydra.main(config_path="../configs", config_name="swim", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run the SWIM benchmark here or submit it, as the composed switches ask.

    Args:
        composed: The SWIM sections and switches, overrides applied.
    """
    run_stage(STAGE, run_swim, composed)


if __name__ == "__main__":
    main()
