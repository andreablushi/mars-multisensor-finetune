"""Running the asked Mars-Bench tasks of one resolution, whichever it is."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import torch
from dhub.store import downloaded_folder, published_dataset_build
from dhub.submit import requested_read_workers
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    log_checkpoint,
    logged_checkpoint,
    resumed_logging,
    start_logging,
)
from torch import nn

from shared.architecture.load import PROTOCOLS, built_benchmark_models
from shared.configs.paths import ARTIFACTS_ROOT, heads_path
from shared.configs.schema import Phase, PretrainedConfig
from shared.dataset.images import CTX
from shared.dataset.models import TaskData
from shared.evaluation import evaluate as evaluation
from shared.finetuning import finetune as finetuning
from shared.logs.benchmark import keyed_scores, log_results
from utils.models import (
    benchmarked_pretrained_model,
    built_pretrained_model,
    protocols_suffix,
)

log = console_logger(__name__)

SCORE_KEY = "{task}/{protocol}/test/{metric}"


def run_mars_bench_tasks(
    config: PretrainedConfig,
    recorded: dict[str, object],
    stage: str,
    folder: str,
    every_task: Sequence[str],
    read_task_data: Callable[..., TaskData],
    task_head_builder: Callable[..., Callable[[], nn.Module]],
    run_name: str,
    phase: str | None,
    baseline: str | None,
    tasks: Sequence[str] | None,
    protocols: Sequence[str] | None,
) -> None:
    """Fine-tune and evaluate the asked protocols on each asked task, or one phase.

    Args:
        config: What the run reads, the model it benchmarks and the stage's section.
        recorded: The config the run is recorded with.
        stage: The stage, naming its config section, job type and logged metrics.
        folder: The folder of the published part the tasks are read from.
        every_task: The resolution's tasks, in order.
        read_task_data: What reads one task's records.
        task_head_builder: What hands back what draws one task's head.
        run_name: What the run is called, which names the model read and the runs.
        phase: "finetune" or "evaluate" to run that one alone, both when None.
        baseline: Which baseline is benchmarked in place of the logged model.
        tasks: The tasks asked, those of the resolution run, all when None.
        protocols: The protocols asked, both when None.
    """
    phases = [Phase(phase)] if phase else list(Phase)
    protocols = protocols or PROTOCOLS
    asked = [one for one in every_task if tasks is None or one in tasks]
    if not asked:
        log.info("%s skipped: it holds none of %s", stage, tasks)
        return
    settings = getattr(config, stage)
    build = published_dataset_build(config, config.dataset.build)
    model, device, layout = built_pretrained_model(config, build)
    layout = layout.only([CTX]).resized(settings.patchsize)
    patch, _ = layout.shapes[CTX]
    workers = requested_read_workers(config, stage)
    seed = config.dataset.seed
    # A run of some tasks or protocols alone never replaces a full one
    tracked = (
        run_name
        + ("" if len(asked) == len(every_task) else "".join(f"-{one}" for one in asked))
        + protocols_suffix(protocols)
    )
    # Both phases log to one tracked run, which the evaluation alone reopens
    kinds = {task: f"heads-{stage}-{task}" for task in asked}
    if Phase.finetune in phases:
        run = start_logging(recorded, tracked, stage, {"device": str(device)})
    else:
        run, _ = resumed_logging(tracked, [stage], kinds[asked[0]], ARTIFACTS_ROOT)
    log.info("%s of %s on %s", stage, tracked, device)
    # MOMO places its patches by their ground side, which the resolution sets
    if config.evaluation.momo:
        config.evaluation.momo.patch_m = patch * settings.pixel_m
    pretrained = benchmarked_pretrained_model(
        config, baseline, model, layout, device, run, run_name
    )
    root = downloaded_folder(
        config, f"{config.dataset.version}-{settings.build}", folder
    )
    scores, images = [], {}
    for task in asked:
        task_config = getattr(settings, task)
        data = read_task_data(
            root,
            task,
            task_config,
            settings,
            patch,
            build.acquisition.get(CTX, ()),
            seed,
        )
        built = partial(
            built_benchmark_models,
            protocols,
            pretrained,
            task_head_builder(task_config, data, config.model, patch, settings.pixel_m),
            config.training.seed,
            device,
        )
        # Train every protocol on the task, its heads logged before the next task
        if Phase.finetune in phases:
            heads = finetuning.finetune(
                built(),
                data,
                build,
                layout,
                task_config.finetune,
                workers,
                seed,
                device,
                run,
                f"{stage}/{task}",
            )
            path = heads_path(tracked, kinds[task])
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(heads, path)
            log_checkpoint(run, path, tracked, kinds[task])
        else:
            path = logged_checkpoint(run, tracked, ARTIFACTS_ROOT, kinds[task])
            heads = torch.load(path, map_location="cpu")
        # Score the heads on the test images, kept at once, and draw some
        if Phase.evaluate in phases:
            task_scores, image = evaluation.evaluate(
                built(heads),
                data,
                build,
                layout,
                task_config.finetune.batch_size,
                task_config.evaluate.qualitative,
                task,
                workers,
                seed,
                device,
            )
            run.summary.update(keyed_scores(task_scores, f"{stage}/{SCORE_KEY}"))
            scores += task_scores
            images[task] = image
    if images:
        log_results(run, stage, f"{stage}/{SCORE_KEY}", scores, images)
    run.finish()
