"""Retrieving the SHARAD crops that show a buried lava flow, by their vectors alone."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from lavaflow.configs import REFLECTOR
from mars_multisensor_dataset.building.configs import sharad
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.architecture.models.context import Pooling
from mars_multisensor_mae.configs.load import named_sample
from mars_multisensor_mae.dataset.loader import tile_loader
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.patches import drawn_arrays
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.evaluation.metrics import ranked_neighbours
from wandb.sdk.wandb_run import Run

from lava_flow.configs.schema import LavaFlowQualitativeConfig
from lava_flow.dataset.loader import read_lavaflow_crops
from lava_flow.evaluation.metrics import lavaflow_scores
from lava_flow.evaluation.vectors import crop_vectors
from lava_flow.logs.images.retrieval import lavaflow_image
from lava_flow.logs.retrieval import LAVAFLOW, SCORE_KEY
from shared.logs.benchmark import log_results


def evaluate_lavaflow(
    model: CrossSensorMAE,
    build: DatasetBuild,
    layout: PatchLayout,
    batch_size: int,
    qualitative_config: LavaFlowQualitativeConfig,
    seed: int,
    workers: int,
    device: torch.device,
    run: Run,
) -> None:
    """Log how early each reflector crop retrieves the others, and draw a few of them.

    Args:
        model: The model, on the device.
        build: The lava flow build, SHARAD crops and their verdicts.
        layout: How SHARAD is cut into patches, and the shape the model reads one in.
        batch_size: How many crops one batch of the vector pass holds.
        qualitative_config: How many reflector crops are drawn beside how many they
            retrieved, ranked by which pooling.
        seed: What fixes the drawn queries.
        workers: How many processes read crops beside the model.
        device: Where the model runs.
        run: The tracked run.
    """
    name = sharad.LAYOUT.instrument
    crops = read_lavaflow_crops(build)
    by_tile = build.read_observation_metadata()
    rows = {
        one.crop: [
            row for row in by_tile[one.tile][name] if row.identifier == one.track
        ]
        for one in crops
    }
    by_crop = replace(
        build, records={crop: {name: held} for crop, held in rows.items()}
    )
    vectors = crop_vectors(
        model,
        tile_loader(
            by_crop,
            rows,
            layout,
            None,
            1.0,
            seed,
            batch_size,
            workers,
            False,
        ),
        device,
    )
    verdicts = np.array([one.verdict for one in crops])
    tracks, tiles = (
        np.array([getattr(one, key) for one in crops]) for key in ("track", "tile")
    )
    same_track = tracks[:, None] == tracks  # (N, N)
    galleries = {
        "track-out": same_track,
        "tile-out": same_track | (tiles[:, None] == tiles),
    }
    queried = verdicts == REFLECTOR  # (N,)
    similarities = {}
    for pooled in vectors:
        row = {crop: at for at, crop in enumerate(pooled.identities)}
        stacked = pooled.instruments[name][[row[one.crop] for one in crops]].astype(
            np.float64
        )
        similarities[pooled.pooling] = stacked @ stacked.T  # (N, N)
    neighbours = {
        pooled: ranked_neighbours(held) for pooled, held in similarities.items()
    }
    scores = lavaflow_scores(neighbours, verdicts, galleries)
    drawn = named_sample(
        np.flatnonzero(queried).tolist(),
        qualitative_config.queries,
        seed,
        "lavaflow/queries",
    )
    ranked = np.where(
        same_track, -np.inf, similarities[Pooling(qualitative_config.pooling)]
    )  # (N, N)
    images = []
    for query in drawn:
        order = np.argsort(-ranked[query], kind="stable")
        retrieved = order[: qualitative_config.top_k]
        shown = [query, *retrieved]
        images.append(
            lavaflow_image(
                [
                    drawn_arrays(build, name, rows[crops[at].crop], layout)
                    for at in shown
                ],
                [crops[at].crop for at in shown],
                verdicts[retrieved].tolist(),
                ranked[query, retrieved].tolist(),
            )
        )
    log_results(run, LAVAFLOW, SCORE_KEY, scores, dict(enumerate(images, 1)))
