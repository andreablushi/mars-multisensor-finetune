"""What the Mars-Bench config holds: the pretrained run's values, and its own."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from shared.configs.schema import OptimizerConfig, PretrainedConfig


class Resolution(StrEnum):
    """The resolutions the tasks are read at."""

    finer = "finer"
    coarser = "coarser"


class TaskKind(StrEnum):
    """What a task asks of an image."""

    classification = "classification"
    segmentation = "segmentation"
    detection = "detection"


@dataclass(kw_only=True)
class TrainingConfig(OptimizerConfig):
    """How a task's heads train, frozen over the model and fine-tuned.

    Attributes:
        batch_size: How many images one batch holds.
        epochs: The most passes over the training images.
        patience: How many passes without a lower validation loss stop a protocol.
        warmup_epochs: How many passes the rate climbs for.
        decay: Whether the rate decays on a cosine after the warmup, else stays.
        max_grad_norm: The norm every step's gradient is clipped to.
    """

    batch_size: int
    epochs: int
    patience: int
    warmup_epochs: int
    decay: bool
    max_grad_norm: float


@dataclass
class TaskConfig:
    """One task, and how its heads train.

    Attributes:
        source: The folder its images are read from.
        kind: What it asks of an image.
        classes: How many classes it has, or object categories when it detects.
        balanced: Whether the loss weighs each class by its inverse frequency.
        training: The name of the training it follows.
        qualitative: How many test images are drawn.
        channels: The image channels read as observations of one sample, at 6 m.
        folds: How many folds its samples are dealt into, at 48 m.
    """

    source: str
    kind: TaskKind
    classes: int
    balanced: bool
    training: str
    qualitative: int
    channels: list[int] = field(default_factory=list)
    folds: int | None = None


@dataclass
class ResolutionConfig:
    """The tasks of one resolution.

    Attributes:
        pixel_m: The ground side of one pixel, in metres.
        augment: Whether training images are flipped and turned.
        trainings: How heads train, by name.
        tasks: Each task, by Mars-Bench's name.
    """

    pixel_m: float
    augment: bool
    trainings: dict[str, TrainingConfig]
    tasks: dict[str, TaskConfig]


@dataclass
class SegmentationLossConfig:
    """MOMO's segmentation loss.

    Attributes:
        dice: The weight of the Dice term.
        cross_entropy: The weight of the class-weighted cross-entropy term.
        boundary: The weight of the boundary term.
        boundary_weight: The extra weight of a boundary pixel in that term.
    """

    dice: float
    cross_entropy: float
    boundary: float
    boundary_weight: float


@dataclass
class UNetFormerConfig:
    """MOMO's UNetFormer decoder.

    Attributes:
        decoder_channels: The channels of its finest stage.
        window: The side in tokens of its local attention windows.
        dropout: The dropout before its last convolution.
    """

    decoder_channels: int
    window: int
    dropout: float


@dataclass
class AttentiveConfig:
    """The attentive head of the 48 m tasks.

    Attributes:
        depth: How many cross-attention blocks its points read the tokens through.
        queries_side: How many detection queries stand along each side of a sample.
    """

    depth: int
    queries_side: int


@dataclass
class MatchingConfig:
    """DETR's matched loss.

    Attributes:
        no_object: The weight of the no-object class in the classification term.
        label: The weight of the classification term.
        l1: The weight of the L1 box term.
        giou: The weight of the generalised IoU term.
    """

    no_object: float
    label: float
    l1: float
    giou: float


@dataclass
class MarsBenchConfig:
    """What the Mars-Bench tasks read and how their heads train.

    Attributes:
        build: The benchmark part the tasks are read from.
        protocols: The protocols trained and evaluated, as PROTOCOLS names them.
        clip_percentiles: The percentiles a 6 m image is clipped at.
        segmentation_loss: MOMO's segmentation loss.
        unetformer: MOMO's segmentation decoder.
        attentive: The attentive head of the 48 m tasks.
        matching: DETR's matched loss.
        finer: The tasks at 6 m.
        coarser: The tasks at 48 m.
    """

    build: str
    protocols: list[str]
    clip_percentiles: list[float]
    segmentation_loss: SegmentationLossConfig
    unetformer: UNetFormerConfig
    attentive: AttentiveConfig
    matching: MatchingConfig
    finer: ResolutionConfig
    coarser: ResolutionConfig


@dataclass(kw_only=True)
class Config(PretrainedConfig):
    """One Mars-Bench benchmark: the pretrained run's values, and how it probes them.

    Attributes:
        mars_bench: The tasks and how their heads train.
    """

    mars_bench: MarsBenchConfig
