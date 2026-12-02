"""What the SWIM benchmark config holds: the pretrained run's values, and its own."""

from __future__ import annotations

from dataclasses import dataclass

from shared.configs.schema import PretrainedConfig


@dataclass
class ProbeConfig:
    """The attentive probe read over the model's tokens.

    Attributes:
        depth: How many cross-attention blocks the attentive probe stacks.
    """

    depth: int


@dataclass
class LoRAConfig:
    """The LoRA updates beside every linear layer of the parts fine-tuning trains.

    Attributes:
        rank: The rank of each update.
        alpha: Each update's scale times the rank.
    """

    rank: int
    alpha: float


@dataclass
class FinetuneConfig:
    """How the attentive probe is trained, frozen over the model and fine-tuned.

    Attributes:
        batch_size: How many tiles one training batch holds, each cut to the budget.
        budget_scale: The most a training batch's budget is multiplied by.
        passes: How many passes over a share of the tiles the head trains for, its
            steps never fewer than min_steps.
        min_steps: The fewest steps a share of the tiles trains for.
        warmup_share: The share of a schedule's steps the rate climbs for before
            the cosine decay.
        head_learning_rate: The head's peak learning rate.
        encoder_learning_rate: The encoders' peak learning rate when fine-tuned, of
            what follows their last block.
        layer_decay: What each fine-tuned layer's rate is multiplied by against the
            next one's.
        lora_learning_rate: The LoRA updates' peak learning rate.
        weight_decay: The AdamW weight decay.
        max_grad_norm: The norm every step's gradient is clipped to.
    """

    batch_size: int
    budget_scale: float
    passes: int
    min_steps: int
    warmup_share: float
    head_learning_rate: float
    encoder_learning_rate: float
    layer_decay: float
    lora_learning_rate: float
    weight_decay: float
    max_grad_norm: float


@dataclass
class ValidationConfig:
    """How each share's head is picked on the validation tiles.

    Attributes:
        sample_size: How many tiles of the k-fold validation fold every validation
            reads, the first of one draw.
        per_share: How many times a share of the tiles is validated, evenly apart,
            kept at its best R2.
    """

    sample_size: int
    per_share: int


@dataclass
class SwimEvaluationConfig:
    """How the benchmark head is measured on the validation and test tiles.

    Attributes:
        batch_size: How many tiles one validation or test batch holds, each read
            as the budget crops covering SWIM's points.
        tiles: The test tiles drawn as SWIM's grid beside the predicted ones, in
            qualitative order.
        shown: The instrument whose every observation of a tile is drawn beneath.
    """

    batch_size: int
    tiles: list[str]
    shown: str


@dataclass
class SwimConfig:
    """What a trained model is probed and fine-tuned on: SWIM's ice under each tile.

    Attributes:
        build: The build whose labelled tiles are read, published as
            <version>-dataset-<build>.
        instruments: The instruments the head reads.
        protocols: The protocols trained and evaluated, as PROTOCOLS names them.
        folds: How many equal folds the labelled tiles are dealt into, the first
            testing, the second validating and the rest training.
        fractions: The shares of the training tiles each protocol is trained on.
        probe: The head's architecture.
        lora: The LoRA protocol's updates.
        finetune: How the head is trained.
        validation: How each share's head is picked.
        evaluation: How the head is measured.
    """

    build: str
    instruments: list[str]
    protocols: list[str]
    folds: int
    fractions: list[float]
    probe: ProbeConfig
    lora: LoRAConfig
    finetune: FinetuneConfig
    validation: ValidationConfig
    evaluation: SwimEvaluationConfig


@dataclass(kw_only=True)
class Config(PretrainedConfig):
    """One SWIM benchmark: the pretrained run's values, and how it probes them.

    Attributes:
        swim: How the model is probed and fine-tuned on SWIM's ice.
    """

    swim: SwimConfig
