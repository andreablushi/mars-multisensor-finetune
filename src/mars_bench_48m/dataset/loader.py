"""The 48 m tasks rebuilt from CTX: their records split by place, and their samples."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
from mars_bench.coarser.artifacts import read_coarser_samples
from mars_bench.coarser.building.artifacts import (
    gap_filled_sample_observation,
    read_sample_observations,
)
from mars_bench.coarser.conequest.artifacts import read_cone_segmentation_labels
from mars_bench.coarser.conequest.targets import cone_mask
from mars_bench.coarser.configs import DATASET_FOLDER
from mars_bench.coarser.domars.artifacts import read_domars_labels
from mars_bench.coarser.models import CoarserSample, CoarserSource
from mars_bench.coarser.split import chip_split, cone_image_split
from mars_multisensor_mae.configs.load import named_seed

from mars_bench_48m.configs.schema import (
    ClassificationTaskConfig,
    MarsBenchConfig,
    TaskConfig,
)
from shared.dataset.models import SPLIT, ImageViews, TaskData, TaskRecord


def sample_views(
    sample: CoarserSample, root: Path, fields: Sequence[str]
) -> ImageViews:
    """Return one sample, its observations filled into one, widest first.

    Args:
        sample: The sample.
        root: Where its source sits.
        fields: The acquisition angles the model reads, as the index names them.

    Returns:
        views: The sample as stored, one observation, an angle it lacks 0.
    """
    observation = gap_filled_sample_observation(
        read_sample_observations(root / DATASET_FOLDER, sample)
    )
    return ImageViews(
        observation.values[None].astype(np.float32),
        observation.measured[None],
        observation.pixel_m,
        np.array(
            [[observation.acquisition.get(name, 0.0) for name in fields]], np.float32
        ),
    )


def read_task_data(
    root: Path,
    task: str,
    task_config: TaskConfig,
    mars_bench_config: MarsBenchConfig,
    patch: int,
    fields: Sequence[str],
    seed: int,
) -> TaskData:
    """Return one task's records, split by place.

    Args:
        root: Where the 48 m sources sit, a folder each.
        task: The task, as Mars-Bench names it.
        task_config: The task, its type telling what it asks of a sample.
        mars_bench_config: The samples' pixel side.
        patch: The side of one patch in pixels, which the samples leave unread.
        fields: The acquisition angles the model reads, as the index names them.
        seed: The run's seed, which fixes the deal.

    Returns:
        data: The records of each split and what reads their samples.
    """
    dealt = named_seed(seed, SPLIT)
    if isinstance(task_config, ClassificationTaskConfig):
        held = root / CoarserSource.domars16k
        samples = {one.sample: one for one in read_coarser_samples(held)}
        labels = read_domars_labels(held)
        split = chip_split(labels, task_config.folds, dealt)
        records = {
            one.sample: TaskRecord(samples[one.sample], one.label, one.side_m)
            for one in labels
        }
    else:
        held = root / CoarserSource.conequest
        samples = {one.sample: one for one in read_coarser_samples(held)}
        labels = read_cone_segmentation_labels(held)
        split = cone_image_split(labels, task_config.folds, dealt)
        side = len(sample_views(samples[labels[0].sample], held, []).values[0])
        records = {
            one.sample: TaskRecord(
                samples[one.sample], cone_mask(one, side, mars_bench_config.pixel_m)
            )
            for one in labels
        }
    return TaskData(
        *([records[name] for name in names] for names in split),
        partial(sample_views, root=held, fields=fields),
    )
