"""Benchmarking one logged model on SWIM's ice: run here by default, or with --dh."""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from dhub.submit import run_stage
from digitalhub_runtime_python import handler
from mars_multisensor_mae.architecture.load import cross_sensor_mae_with_logged_weights
from mars_multisensor_mae.configs.load import named_sample
from mars_multisensor_mae.evaluation.baselines import RandomBaseline
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    log_checkpoint,
    resumed_logging,
    start_logging,
)
from utils.models import built_benchmark_model, built_pretrained_model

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
    """Fine-tune and evaluate both protocols over one logged model, or one of the two.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        finetune: Whether to fine-tune and log the heads, both phases when neither
            is asked.
        evaluate: Whether to evaluate the logged heads on the test tiles.
        baseline: Which baseline is benchmarked in place of the logged model,
            "random" keeping the seed's own weights.
    """
    config, recorded = load_config(run_name, overrides or [])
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
    mae = (
        model
        if baseline == RandomBaseline.name
        else cross_sensor_mae_with_logged_weights(model, run, run_name, ARTIFACTS_ROOT)
    )
    # Train both protocols on each share of the training tiles, kept at their best
    if finetune or not evaluate:
        heads = {}
        for share, tiles in shares.items():
            num_steps = share_steps[share]
            heads[share] = finetuning.finetune(
                built_benchmark_model(config, mae, device),
                build,
                tiles,
                checked,
                targets,
                spread,
                layout.only(config.benchmark.instruments),
                config.dataset.budget,
                settings.budget_scale,
                settings.batch_size,
                config.benchmark.evaluation.batch_size,
                workers,
                num_steps,
                round(num_steps * settings.warmup_share),
                math.ceil(num_steps / config.benchmark.validation.per_share),
                settings.head_learning_rate,
                settings.encoder_learning_rate,
                settings.weight_decay,
                settings.max_grad_norm,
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
                share: built_benchmark_model(config, mae, device, heads[share])
                for share in shares
            },
            build,
            test,
            targets,
            config.benchmark.instruments,
            layout,
            config.dataset.budget,
            config.benchmark.evaluation.batch_size,
            config.benchmark.evaluation.tiles,
            config.benchmark.evaluation.shown,
            config.dataset.seed,
            workers,
            device,
            run,
        )
    run.finish()


if __name__ == "__main__":
    run_stage(
        BENCHMARK,
        run_benchmark,
        __doc__,
        {
            "finetune": "fine-tune and log the heads alone",
            "evaluate": "evaluate the logged heads alone",
        },
        {"baseline": ([RandomBaseline.name], "benchmark a baseline, not the model")},
    )
