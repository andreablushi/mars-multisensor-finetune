"""Building every protocol's model over one pretrained model."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from mars_multisensor_mae.configs.load import named_rng
from torch import Tensor, nn

from shared.architecture.benchmark_model import BenchmarkModel
from shared.architecture.pretrained import Pretrained

PROTOCOLS = ("probe", "fine-tune")

FINETUNED = {"attentive-probe": False, "probe": False, "fine-tune": True}


def built_benchmark_models(
    protocols: Sequence[str],
    pretrained: Pretrained,
    drawn_head: Callable[[], nn.Module],
    seed: int,
    device: torch.device,
    heads: Mapping[str, Mapping[str, Tensor]] | None = None,
) -> dict[str, BenchmarkModel]:
    """Return each protocol's model over one pretrained model, its head drawn alike.

    Args:
        protocols: The protocols, as FINETUNED names them.
        pretrained: The MAE or a baseline, shared by the frozen protocol.
        drawn_head: What draws one head.
        seed: What fixes each head as drawn.
        device: Where the models run.
        heads: The trained weights to load, keyed by protocol, then by name, or None
            to keep them as drawn.

    Returns:
        models: Each protocol's model on the device, keyed by protocol.
    """
    models = {}
    for protocol in protocols:
        with named_rng(seed, "benchmark/probe"):
            head = drawn_head()
        model = BenchmarkModel(pretrained, head, FINETUNED[protocol]).to(device)
        if heads:
            model.load_state_dict(model.state_dict() | dict(heads[protocol]))
        models[protocol] = model
    return models
