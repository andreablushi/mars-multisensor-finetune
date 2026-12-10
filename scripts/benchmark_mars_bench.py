"""Benchmarking one logged model on Mars-Bench's CTX tasks, here or with dh=true."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import hydra
import torch
from dhub.store import downloaded_folder, published_dataset_build
from dhub.submit import requested_read_workers, run_stage
from digitalhub_runtime_python import handler
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    log_checkpoint,
    resumed_logging,
    start_logging,
)
from omegaconf import DictConfig
from utils.models import (
    benchmarked_pretrained_model,
    built_mars_bench_models,
    built_pretrained_model,
    overrides_with_baseline_instruments,
    protocols_suffix,
)

from mars_bench_ctx.configs.schema import Config, Resolution
from mars_bench_ctx.dataset.loader import CTX, balanced_class_weights
from mars_bench_ctx.dataset.task import read_task_data
from mars_bench_ctx.evaluation import evaluate as evaluation
from mars_bench_ctx.finetuning import finetune as finetuning
from mars_bench_ctx.logs.benchmark import (
    HEADS,
    benchmark_stage,
    finetune_stage,
    log_benchmark,
)
from shared.configs.load import load_config
from shared.configs.paths import ARTIFACTS_ROOT, heads_path

log = console_logger(__name__)

STAGE = "mars_bench"


@handler()
def run_mars_bench(
    run_name: str,
    overrides: list[str] | None = None,
    finetune: bool = False,
    evaluate: bool = False,
    baseline: str | None = None,
    resolution: str | None = None,
) -> None:
    """Fine-tune and evaluate the asked protocols on each Mars-Bench task, or one phase.

    Each resolution is tracked as its own run, of job type mars-bench-<resolution>.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked runs.
        overrides: What to change in the configs, as dotted keys, over the trained
            run's logged values and this repository's yamls.
        finetune: Whether to fine-tune and log the heads, both phases when neither
            is asked.
        evaluate: Whether to evaluate the logged heads on the test images.
        baseline: Which baseline is benchmarked in place of the logged model,
            "random" keeping the seed's own weights, "momo" MOMO's on CTX alone.
        resolution: The resolution benchmarked, finer or coarser, both when None.
    """
    config, recorded = load_config(
        Config,
        STAGE,
        run_name,
        overrides_with_baseline_instruments(overrides, baseline),
    )
    build = published_dataset_build(config, config.dataset.build)
    model, device, layout = built_pretrained_model(config, build)
    layout = layout.only([CTX])
    patch = layout.shapes[CTX][0]
    fields = build.acquisition.get(CTX, ())
    workers = requested_read_workers(config, STAGE)
    trains, tests = finetune or not evaluate, evaluate or not finetune
    # A run of some protocols alone is tracked apart, never replacing a full one
    tracked = run_name + protocols_suffix(config.mars_bench.protocols)
    published = f"{config.dataset.version}-{config.mars_bench.build}"
    for held in [Resolution(resolution)] if resolution else list(Resolution):
        settings = getattr(config.mars_bench, held)
        stage, kind = benchmark_stage(held), f"{HEADS}-{benchmark_stage(held)}"
        # Both phases log to one tracked run, which the evaluation alone reopens
        path = heads_path(tracked, kind)
        if trains:
            run = start_logging(
                recorded,
                tracked,
                stage,
                {"device": str(device)},
                [finetune_stage(held)],
            )
        else:
            run, path = resumed_logging(
                tracked, [stage, finetune_stage(held)], kind, ARTIFACTS_ROOT
            )
        log.info("%s of %s on %s", stage, tracked, device)
        # MOMO places its patches by their ground side, which the resolution sets
        momo = config.evaluation.momo
        if momo:
            momo = replace(momo, patch_m=patch * settings.pixel_m)
        pretrained = benchmarked_pretrained_model(
            replace(config, evaluation=replace(config.evaluation, momo=momo)),
            baseline,
            model,
            layout,
            device,
            run,
            run_name,
        )
        root = downloaded_folder(config, published, held)
        heads = {} if trains else torch.load(path, map_location="cpu")
        scores, images = [], []
        for task, task_config in settings.tasks.items():
            data = read_task_data(
                root,
                held,
                task_config,
                config.mars_bench,
                patch,
                fields,
                config.dataset.seed,
            )
            training = settings.trainings[task_config.training]
            weights = (
                balanced_class_weights(
                    [one.target for one in data.training], task_config.classes
                )
                if task_config.balanced
                else None
            )
            built = partial(
                built_mars_bench_models,
                config,
                held,
                task_config,
                pretrained,
                patch,
                data.read_views(data.test[0].source).values.shape[-1],
                weights,
                device,
            )
            # Train every protocol on the task, each kept at its lowest validation loss
            if trains:
                heads[task] = finetuning.finetune(
                    built(),
                    data,
                    build,
                    layout,
                    training,
                    settings.augment,
                    task_config.kind,
                    task,
                    workers,
                    config.dataset.seed,
                    device,
                    run,
                    stage,
                )
            # Score the heads on the test images and draw the first ones
            if tests:
                held_scores, image = evaluation.evaluate(
                    built(heads[task]),
                    data,
                    build,
                    layout,
                    task_config,
                    task,
                    training.batch_size,
                    workers,
                    config.dataset.seed,
                    device,
                )
                scores += held_scores
                images.append(image)
        if trains:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(heads, path)
            log_checkpoint(run, path, tracked, kind)
        if tests:
            log_benchmark(run, stage, scores, images)
        run.finish()


@hydra.main(config_path="../configs", config_name="mars_bench", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run the Mars-Bench benchmark here or submit it, as the composed switches ask.

    Args:
        composed: The Mars-Bench section and switches, overrides applied.
    """
    run_stage(STAGE, run_mars_bench, composed)


if __name__ == "__main__":
    main()
