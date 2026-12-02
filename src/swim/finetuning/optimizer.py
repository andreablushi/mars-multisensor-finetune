"""The optimizer and learning rate schedule one protocol's model steps with."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from mars_multisensor_mae.training.optimizer import (
    decayed_parameter_groups,
    grouped_optimizer_and_schedule,
)
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from swim.architecture import BenchmarkModel
from swim.architecture.finetune_model import FinetunedModel
from swim.configs.schema import FinetuneConfig


def layer_decay_groups(
    layers: Sequence[Iterable[nn.Parameter]],
    learning_rate: float,
    weight_decay: float,
    layer_decay: float,
) -> list[dict[str, object]]:
    """Return AdamW's groups over some layers, each layer's rate decayed from the last.

    Args:
        layers: Each layer's parameters, from the input to the output.
        learning_rate: The last layer's peak learning rate.
        weight_decay: The AdamW weight decay of every matrix.
        layer_decay: What each layer's rate is multiplied by against the next one's.

    Returns:
        groups: Each layer's matrices and the rest, each a group when it holds a
            parameter.
    """
    return [
        group
        for depth, parameters in enumerate(layers)
        for group in decayed_parameter_groups(
            parameters,
            learning_rate * layer_decay ** (len(layers) - 1 - depth),
            weight_decay,
        )
    ]


def optimizer_and_schedule(
    model: BenchmarkModel,
    finetune_config: FinetuneConfig,
    warmup_steps: int,
    num_steps: int,
) -> tuple[torch.optim.AdamW, LambdaLR]:
    """Return AdamW over a model's trained weights, the probe and the MAE apart.

    Args:
        model: The model, its frozen weights left out.
        finetune_config: The probe's, the encoders' and the LoRA updates' peak
            learning rates, the encoders' layer decay and the AdamW weight decay of
            every matrix.
        warmup_steps: How many steps the rate climbs before the cosine decay.
        num_steps: How many steps the schedule runs for.

    Returns:
        optimizer: AdamW with torch's betas, the probe at the head rate and the MAE at
            the encoder rate decayed layer by layer, or its LoRA updates at theirs,
            vectors undecayed.
        scheduler: The warmup and cosine decay its rates follow.
    """
    decay = finetune_config.weight_decay
    trained = (
        layer_decay_groups(
            model.pretrained.finetuned_layers(),
            finetune_config.encoder_learning_rate,
            decay,
            finetune_config.layer_decay,
        )
        if isinstance(model, FinetunedModel)
        else decayed_parameter_groups(
            [one for one in model.pretrained.parameters() if one.requires_grad],
            finetune_config.lora_learning_rate,
            decay,
        )
    )
    return grouped_optimizer_and_schedule(
        decayed_parameter_groups(
            model.probe.parameters(), finetune_config.head_learning_rate, decay
        )
        + trained,
        (0.9, 0.999),
        None,
        warmup_steps,
        num_steps,
    )
