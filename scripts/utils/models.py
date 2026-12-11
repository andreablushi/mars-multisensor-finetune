"""Building the pretrained model a config and a build settle."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from mars_multisensor_dataset.building.configs.ctx import LAYOUT
from mars_multisensor_mae.architecture.load import (
    built_cross_sensor_mae,
    cross_sensor_mae_with_logged_weights,
)
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.evaluation.baselines import MOMOBaseline, RandomBaseline
from wandb.sdk.wandb_run import Run

from shared.architecture.load import FINETUNED
from shared.architecture.pretrained import Pretrained, PretrainedMAE, PretrainedMOMO
from shared.configs.paths import ARTIFACTS_ROOT
from shared.configs.schema import PretrainedConfig


def protocols_suffix(protocols: Sequence[str]) -> str:
    """Return what a run of some protocols adds to its name, nothing for a full run.

    Args:
        protocols: The protocols the run trains.

    Returns:
        suffix: "" when both a frozen and a fine-tuned protocol run, else
            "-<protocol>" for each.
    """
    if {FINETUNED[one] for one in protocols} == {False, True}:
        return ""
    return "".join(f"-{one}" for one in protocols)


def overrides_with_baseline_instruments(
    overrides: list[str] | None, baseline: str | None
) -> list[str]:
    """Return the overrides, CTX alone set as the instruments when the baseline is MOMO.

    Args:
        overrides: What to change in the configs, as dotted keys, or None.
        baseline: Which baseline is benchmarked in place of the logged model, or None.

    Returns:
        overrides: The same, with the instruments MOMO reads last when it is the one.
    """
    held = overrides or []
    if baseline == MOMOBaseline.name:
        return [*held, f"++model.instruments=[{LAYOUT.instrument}]"]
    return held


def built_pretrained_model(
    config: PretrainedConfig, build: DatasetBuild
) -> tuple[CrossSensorMAE, torch.device, PatchLayout]:
    """Return the pretrained run's model a build's patch layout settles, on its device.

    Args:
        config: What the run reads and the model it benchmarks.
        build: The build whose instruments settle the patch layout.

    Returns:
        model: The model, on its device, its weights as drawn.
        device: Where it runs.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
    """
    return built_cross_sensor_mae(
        build,
        config.model,
        config.dataset.patchsize,
        config.training.seed,
    )


def benchmarked_pretrained_model(
    config: PretrainedConfig,
    baseline: str | None,
    model: CrossSensorMAE,
    layout: PatchLayout,
    device: torch.device,
    run: Run,
    run_name: str,
) -> Pretrained:
    """Return the pretrained model a benchmark reads: the logged MAE or a baseline.

    Args:
        config: What the run reads and the model it benchmarks.
        baseline: "random" for the MAE as its seed draws it, "momo" for MOMO on CTX
            alone, or None for the logged weights.
        model: The MAE as its seed draws it, on the device.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
        device: Where the model runs.
        run: The tracked run the logged weights are fetched through.
        run_name: What the pretrained run is called.

    Returns:
        pretrained: The MAE without its decoders, or MOMO.
    """
    if baseline == RandomBaseline.name:
        return PretrainedMAE(model)
    if baseline == MOMOBaseline.name:
        return PretrainedMOMO(
            MOMOBaseline.fetch_checkpoint(
                ARTIFACTS_ROOT, config.evaluation.momo, layout, device
            )
        )
    return PretrainedMAE(
        cross_sensor_mae_with_logged_weights(model, run, run_name, ARTIFACTS_ROOT)
    )
