"""The optimizer and learning rate schedule one protocol's model steps with."""

from __future__ import annotations

import torch
from mars_multisensor_mae.training.optimizer import (
    decayed_parameter_groups,
    grouped_optimizer_and_schedule,
)
from torch.optim.lr_scheduler import LambdaLR

from swim.architecture import BenchmarkModel
from swim.architecture.lora_model import LoRAModel
from swim.configs.schema import FinetuneConfig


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
            learning rates, and the AdamW weight decay of every matrix.
        warmup_steps: How many steps the rate climbs before the cosine decay.
        num_steps: How many steps the schedule runs for.

    Returns:
        optimizer: AdamW with torch's betas, the probe at the head rate and the MAE at
            the encoder rate, or its LoRA updates at theirs, vectors undecayed.
        scheduler: The warmup and cosine decay its rates follow.
    """
    trained = [one for one in model.pretrained.parameters() if one.requires_grad]
    decay = finetune_config.weight_decay
    rate = (
        finetune_config.lora_learning_rate
        if isinstance(model, LoRAModel)
        else finetune_config.encoder_learning_rate
    )
    return grouped_optimizer_and_schedule(
        decayed_parameter_groups(
            model.probe.parameters(), finetune_config.head_learning_rate, decay
        )
        + decayed_parameter_groups(trained, rate, decay),
        (0.9, 0.999),
        None,
        warmup_steps,
        num_steps,
    )
