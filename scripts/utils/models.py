"""Building the pretrained model a config and a build settle, and the models over it."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import torch
from mars_multisensor_dataset.building.configs.ctx import LAYOUT
from mars_multisensor_mae.architecture.load import (
    built_cross_sensor_mae,
    cross_sensor_mae_with_logged_weights,
)
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.load import named_rng
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.evaluation.baselines import MOMOBaseline, RandomBaseline
from torch import Tensor, nn
from wandb.sdk.wandb_run import Run

from mars_bench_ctx.architecture.classification import (
    AttentiveClassificationHead,
    PooledLinearHead,
)
from mars_bench_ctx.architecture.detection import (
    AttentiveDetectionHead,
    FasterRCNNHead,
)
from mars_bench_ctx.architecture.segmentation import (
    AttentiveSegmentationHead,
    UNetFormerHead,
)
from mars_bench_ctx.configs.schema import Config as MarsBenchCtxConfig
from mars_bench_ctx.configs.schema import Resolution, TaskConfig, TaskKind
from shared.architecture import BenchmarkModel
from shared.architecture.components.attentive_probe import AttentiveProbe
from shared.architecture.protocols import FinetunedModel, FrozenModel
from shared.configs.paths import ARTIFACTS_ROOT
from shared.configs.schema import PretrainedConfig
from shared.interface.mae import PretrainedMAE
from shared.interface.momo import PretrainedMOMO
from shared.interface.pretrained import Pretrained
from swim.configs.schema import Config
from swim.dataset.loader import SWIM_POINTS, TARGETS

PROTOCOLS = {
    "attentive-probe": FrozenModel,
    "probe": FrozenModel,
    "fine-tune": FinetunedModel,
}


def protocols_suffix(protocols: Sequence[str]) -> str:
    """Return what a run of some protocols adds to its name, nothing for a full run.

    Args:
        protocols: The protocols the run trains.

    Returns:
        suffix: "" when both a frozen and a fine-tuned protocol run, else
            "-<protocol>" for each.
    """
    if {PROTOCOLS[one] for one in protocols} == {FrozenModel, FinetunedModel}:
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


def built_protocol_models(
    protocols: Sequence[str],
    pretrained: Pretrained,
    drawn_probe: Callable[[], nn.Module],
    seed: int,
    device: torch.device,
    heads: Mapping[str, Mapping[str, Tensor]] | None = None,
) -> dict[str, BenchmarkModel]:
    """Return each protocol's model over one pretrained model, its head drawn alike.

    Args:
        protocols: The protocols, as PROTOCOLS names them.
        pretrained: The MAE or a baseline, its weights left as they are, shared by the
            frozen protocol.
        drawn_probe: What draws one head.
        seed: What fixes each head as drawn.
        device: Where the models run.
        heads: The trained weights to load, keyed by protocol, then by parameter,
            or None to keep them as drawn.

    Returns:
        models: Each protocol's model on the device, keyed by protocol.
    """
    models = {}
    for protocol in protocols:
        with named_rng(seed, "benchmark/probe"):
            probe = drawn_probe()
        model = PROTOCOLS[protocol](pretrained, probe).to(device)
        if heads:
            model.load_state_dict(model.state_dict() | dict(heads[protocol]))
        models[protocol] = model
    return models


def built_benchmark_model(
    config: Config,
    pretrained: Pretrained,
    device: torch.device,
    heads: Mapping[str, Mapping[str, Tensor]] | None = None,
) -> dict[str, BenchmarkModel]:
    """Return each asked protocol's model over one pretrained model, probes drawn alike.

    Args:
        config: What the run reads and the model it benchmarks.
        pretrained: The MAE or a baseline, its weights left as they are, shared by the
            frozen protocol.
        device: Where the models run.
        heads: The trained weights to load, keyed by protocol, then by parameter,
            or None to keep them as drawn.

    Returns:
        models: Of the attentive probe over the frozen pretrained model and over a
            copy with its fine-tuned parts trained, those `swim.protocols` asks, on
            the device, keyed by protocol.
    """
    return built_protocol_models(
        config.swim.protocols,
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
        heads,
    )


def built_mars_bench_models(
    config: MarsBenchCtxConfig,
    resolution: Resolution,
    task_config: TaskConfig,
    pretrained: Pretrained,
    patch: int,
    side: int,
    weights: Tensor | None,
    device: torch.device,
    heads: Mapping[str, Mapping[str, Tensor]] | None = None,
) -> dict[str, BenchmarkModel]:
    """Return each asked protocol's model over a pretrained model on a Mars-Bench task.

    At 6 m the heads are MOMO's, Faster R-CNN's for detection as Mars-Bench trains;
    at 48 m every kind of task reads the tokens through the attentive head.

    Args:
        config: What the run reads, the model it benchmarks and the heads' settings.
        resolution: The resolution the task is read at.
        task_config: The task.
        pretrained: The MAE or a baseline, shared by the frozen protocol.
        patch: The side of one patch in pixels.
        side: The side of a 48 m sample in pixels.
        weights: Each class's weight in the loss, or None for even. (C,)
        device: Where the models run.
        heads: The trained weights to load, keyed by protocol, then by name, or None
            to keep them as drawn.

    Returns:
        models: Of the head over the frozen pretrained model and over a copy with its
            fine-tuned parts trained, those `mars_bench.protocols` asks, keyed by
            protocol.
    """
    held = config.mars_bench
    pixel_m = getattr(held, resolution).pixel_m
    dim, attention = config.model.encoder_dim, config.model.encoder_heads
    classes, depth = task_config.classes, held.attentive.depth
    drawn = {
        (Resolution.finer, TaskKind.classification): partial(
            PooledLinearHead, dim, classes, weights
        ),
        (Resolution.finer, TaskKind.segmentation): partial(
            UNetFormerHead,
            dim,
            classes,
            weights,
            held.segmentation_loss,
            held.unetformer,
            patch,
            patch * pixel_m,
        ),
        (Resolution.finer, TaskKind.detection): partial(
            FasterRCNNHead, dim, classes, patch, patch * pixel_m
        ),
        (Resolution.coarser, TaskKind.classification): partial(
            AttentiveClassificationHead, dim, attention, depth, classes, weights
        ),
        (Resolution.coarser, TaskKind.segmentation): partial(
            AttentiveSegmentationHead,
            dim,
            attention,
            depth,
            classes,
            weights,
            held.segmentation_loss,
            side // patch,
            patch,
            patch * pixel_m,
        ),
        (Resolution.coarser, TaskKind.detection): partial(
            AttentiveDetectionHead,
            dim,
            attention,
            depth,
            classes,
            held.matching,
            held.attentive.queries_side,
            side,
            pixel_m,
        ),
    }[(resolution, task_config.kind)]
    return built_protocol_models(
        held.protocols, pretrained, drawn, config.training.seed, device, heads
    )
