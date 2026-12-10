"""What every task's config holds: the pretrained run's values and the platform."""

from __future__ import annotations

from dataclasses import dataclass, field

from mars_multisensor_mae.configs.schema import (
    DigitalHubConfig,
    ModelConfig,
    MOMOConfig,
)
from omegaconf import II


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
