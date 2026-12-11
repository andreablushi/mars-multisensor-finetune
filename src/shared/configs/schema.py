"""What every task's config holds: the pretrained run's values and the platform."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from mars_multisensor_mae.configs.schema import (
    DigitalHubConfig,
    ModelConfig,
    MOMOConfig,
)
from omegaconf import II


class Phase(StrEnum):
    """The phases of a benchmark, one run alone or both in turn."""

    finetune = "finetune"
    evaluate = "evaluate"


@dataclass
class DatasetConfig:
    """What the pretrained run read of the published dataset, and how it cut it.

    Attributes:
        version: The dataset version every build is read from.
        build: The build the run trained on, whose stats normalise another version.
        stats_version: The version whose training build sets the normalising
            constants, the version itself for runs that logged none.
        root: Where every build sits on this machine, under a directory of its own name.
        clip: The low and high each instrument's values are clipped to, None for open.
        sharad_atmosphere_cropping: Whether SHARAD is cropped below its atmosphere.
        acquisition: The acquisition angles of each instrument, as the index names them.
        patchsize: A patch's extent per axis and instrument, an omitted axis whole.
        budget: How many patches of each instrument a crop keeps.
        budget_scale: The most a training batch's budget is multiplied by.
        seed: The number every named draw derives its own seed from.
    """

    version: str
    build: str
    clip: dict[str, list[float | None]]
    sharad_atmosphere_cropping: bool
    acquisition: dict[str, list[str]]
    patchsize: dict[str, dict[str, int]]
    budget: dict[str, int]
    budget_scale: float
    seed: int
    stats_version: str = "${dataset.version}"
    root: str = "data/dataset"


@dataclass
class TrainingConfig:
    """What the pretrained run's model was drawn from.

    Attributes:
        seed: What the model's initial weights, the probes' included, are drawn
            from, the dataset's seed for runs that logged none.
    """

    seed: int = II("dataset.seed")


@dataclass
class EvaluationConfig:
    """Which MOMO checkpoint the momo baseline reads, as the pretrained run logged it.

    Attributes:
        momo: The Hugging Face repository, the checkpoint and the patch extent, None
            for runs that logged none.
    """

    momo: MOMOConfig | None = None


@dataclass(kw_only=True)
class OptimizerConfig:
    """The rates a head and the fine-tuned encoders train at.

    Attributes:
        head_learning_rate: The head's peak learning rate.
        encoder_learning_rate: The encoders' peak learning rate when fine-tuned, of
            what follows their last block.
        layer_decay: What each fine-tuned layer's rate is multiplied by against the
            next one's.
        weight_decay: The AdamW weight decay.
    """

    head_learning_rate: float
    encoder_learning_rate: float
    layer_decay: float
    weight_decay: float


@dataclass(kw_only=True)
class ImageFinetuneConfig(OptimizerConfig):
    """How the heads of a Mars-Bench task train.

    Attributes:
        augment: Whether training images are flipped and turned.
        batch_size: How many images one batch holds.
        epochs: The most passes over the training images.
        patience: How many passes without a lower validation loss stop a protocol.
        cosine_decay: Whether the rate decays on a cosine, else stays.
        max_grad_norm: The norm every step's gradient is clipped to.
    """

    augment: bool
    batch_size: int
    epochs: int
    patience: int
    cosine_decay: bool
    max_grad_norm: float


@dataclass(kw_only=True)
class ClassificationFinetuneConfig(ImageFinetuneConfig):
    """How the heads naming a class train.

    Attributes:
        balanced: Whether the loss weighs each class by its inverse frequency.
    """

    balanced: bool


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


@dataclass(kw_only=True)
class SegmentationFinetuneConfig(ClassificationFinetuneConfig):
    """How the heads naming each pixel's class train.

    Attributes:
        loss: The weight of each loss term.
    """

    loss: SegmentationLossConfig


@dataclass
class ImageEvaluateConfig:
    """How the heads of a Mars-Bench task are measured.

    Attributes:
        qualitative: How many test images are drawn.
    """

    qualitative: int


@dataclass(kw_only=True)
class PretrainedConfig:
    """The pretrained run's values a task reads, and where the task runs.

    Attributes:
        dataset: What the pretrained run read.
        model: What the pretrained run trained, and which parts read the cluttergram
            and the acquisition angles.
        training: What the pretrained run's model was drawn from.
        digitalhub: Where and how each stage runs on DigitalHub.
        evaluation: Which MOMO checkpoint the momo baseline reads.
    """

    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    digitalhub: DigitalHubConfig
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
