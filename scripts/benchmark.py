"""Benchmarking one logged model on SWIM's ice: run here by default, or with dh=true."""

from __future__ import annotations

import os

import hydra
import numpy as np
import torch
from dhub.submit import run_stage
from digitalhub_runtime_python import handler
from mars_multisensor_dataset.building.configs.ctx import LAYOUT
from mars_multisensor_mae.architecture.load import cross_sensor_mae_with_logged_weights
from mars_multisensor_mae.configs.load import named_sample
from mars_multisensor_mae.evaluation.baselines import MOMOBaseline, RandomBaseline
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    log_checkpoint,
    resumed_logging,
    start_logging,
)
from omegaconf import DictConfig
from utils.models import built_benchmark_model, built_pretrained_model

from architecture.components.pretrained import PretrainedMAE
from baseline.momo import PretrainedMOMO
from configs.load import load_config
from configs.paths import ARTIFACTS_ROOT, heads_path
from dataset.loader import balanced_kfold_tile_split, swim_targets_by_tile
from evaluation import evaluate as evaluation
from finetuning import finetune as finetuning
from logs.benchmark import BENCHMARK, FINETUNE, HEADS

if "SLURM_JOB_ID" in os.environ:
    from leonardo.store import published_dataset_build, published_ice_labels
    from leonardo.submit import requested_read_workers
else:
    from dhub.store import published_dataset_build, published_ice_labels
    from dhub.submit import requested_read_workers

log = console_logger(__name__)


@handler()
def run_benchmark(
    run_name: str,
    overrides: list[str] | None = None,
    finetune: bool = False,
    evaluate: bool = False,
    baseline: str | None = None,
) -> None:
    """Fine-tune and evaluate every protocol over one logged model, or one of the two.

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
        ValueError: When MOMO is asked to read other instruments than CTX.
    """
    config, recorded = load_config(run_name, overrides or [])
    alone = [LAYOUT.instrument]
    if baseline == MOMOBaseline.name and config.benchmark.instruments != alone:
        raise ValueError("momo reads CTX alone: pass ++model.instruments=[CTX]")
    build = published_dataset_build(config, config.benchmark.build)
    model, device, layout = built_pretrained_model(config, build)
    workers = requested_read_workers(config, BENCHMARK)
    left = [
        one
        for one in config.model.instruments
        if one not in config.benchmark.instruments
    ]
    tracked = run_name + "".join(f"-no-{one.lower()}" for one in left)
    # Split the labelled tiles of the build by square
    by_tile = build.read_observation_metadata()
    labels = {
        tile: one
        for tile, one in published_ice_labels(config).items()
        if tile in by_tile
    }
    training, validation, test = balanced_kfold_tile_split(
        labels, config.benchmark.folds, config.dataset.seed
    )
    targets = swim_targets_by_tile(labels)
    spread = np.stack([targets[tile] for tile in training]).std(axis=(0, 1))  # (Z,)
    settings = config.benchmark.finetune
    # Each share is the first tiles of one draw, so a larger share holds the smaller
    drawn = named_sample(
        training, len(training), config.dataset.seed, "benchmark/fraction"
    )
    shares = {
        f"{round(100 * fraction)}pct": drawn[: round(fraction * len(training))]
        for fraction in sorted(config.benchmark.fractions)
    }
    # Each share trains for its passes, never fewer than the fewest steps
    share_steps = {
        share: max(
            round(settings.passes * len(tiles) / settings.batch_size),
            settings.min_steps,
        )
        for share, tiles in shares.items()
    }
    # Every share is validated on the same first tiles of one draw
    checked = named_sample(
        validation,
        config.benchmark.validation.sample_size,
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
    if baseline == RandomBaseline.name:
        pretrained = PretrainedMAE(model)
    elif baseline == MOMOBaseline.name:
        pretrained = PretrainedMOMO(
            MOMOBaseline.fetch_checkpoint(
                ARTIFACTS_ROOT, config.evaluation.momo, layout, device
            )
        )
    else:
        pretrained = PretrainedMAE(
            cross_sensor_mae_with_logged_weights(model, run, run_name, ARTIFACTS_ROOT)
        )
    # Train every protocol on each share of the training tiles, kept at their best
    if finetune or not evaluate:
        heads = {}
        for share, tiles in shares.items():
            num_steps = share_steps[share]
            heads[share] = finetuning.finetune(
                built_benchmark_model(config, pretrained, device),
                build,
                tiles,
                checked,
                targets,
                spread,
                layout.only(config.benchmark.instruments),
                config.dataset.budget,
                config.benchmark,
                workers,
                num_steps,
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
            config.benchmark,
            config.dataset.seed,
            workers,
            device,
            run,
        )
    run.finish()


@hydra.main(
    config_path="../configs", config_name="scripts/benchmark", version_base="1.3"
)
def main(composed: DictConfig) -> None:
    """Run the benchmark here or submit it, as the composed switches ask.

    Args:
        composed: The benchmark's sections and switches, overrides applied.
    """
    run_stage(BENCHMARK, run_benchmark, composed)


if __name__ == "__main__":
    main()
