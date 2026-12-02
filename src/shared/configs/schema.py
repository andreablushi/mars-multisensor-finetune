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
    """Which acquisition angles the pretrained run's model reads.

    Attributes:
        acquisition: Whether the decoders read the acquisition angles.
        acquisition_in_encoders: Whether the encoders read them too, true for runs
            that logged none.
        acquisition_encoding: How the angles become the offset added to a token,
            "linear" for runs that logged none.
        acquisition_frequencies: How many multiples of each angle a Fourier encoding
            reads.
        seed: What the model's initial weights, the probes' included, are drawn
            from, the dataset's seed for runs that logged none.
    """

    acquisition: bool
    acquisition_in_encoders: bool = True
    acquisition_encoding: str = "linear"
    acquisition_frequencies: int = 4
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
class PretrainedConfig:
    """The pretrained run's values a task reads, and where the task runs.

    Attributes:
        dataset: What the pretrained run read.
        model: What the pretrained run trained.
        training: Which acquisition angles the pretrained model reads.
        digitalhub: Where and how each stage runs on DigitalHub.
        evaluation: Which MOMO checkpoint the momo baseline reads.
    """

    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    digitalhub: DigitalHubConfig
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
