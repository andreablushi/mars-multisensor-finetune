"""What the 48 m Mars-Bench config holds: the pretrained run's values, and its own."""

from __future__ import annotations

from dataclasses import dataclass

from shared.configs.schema import (
    ClassificationFinetuneConfig,
    ImageEvaluateConfig,
    PretrainedConfig,
    SegmentationFinetuneConfig,
)


@dataclass
class AttentiveConfig:
    """The attentive head.

    Attributes:
        depth: How many cross-attention blocks its points read the tokens through.
    """

    depth: int


@dataclass
class ClassificationTaskConfig:
    """One task naming a sample's class.

    Attributes:
        classes: How many classes it has.
        folds: How many folds its samples are dealt into.
        probe: Its attentive head.
        finetune: How its heads train.
        evaluate: How its heads are measured.
    """

    classes: int
    folds: int
    probe: AttentiveConfig
    finetune: ClassificationFinetuneConfig
    evaluate: ImageEvaluateConfig


@dataclass
class SegmentationTaskConfig:
    """One task naming each pixel's class.

    Attributes:
        classes: How many classes it has.
        folds: How many folds its samples are dealt into.
        probe: Its attentive head.
        finetune: How its heads train.
        evaluate: How its heads are measured.
    """

    classes: int
    folds: int
    probe: AttentiveConfig
    finetune: SegmentationFinetuneConfig
    evaluate: ImageEvaluateConfig


TaskConfig = ClassificationTaskConfig | SegmentationTaskConfig


@dataclass
class MarsBenchConfig:
    """What the 48 m tasks read and how their heads train.

    Attributes:
        build: The benchmark part the tasks are read from.
        pixel_m: The ground side of one pixel, in metres.
        domars16k: DoMars16k's landforms.
        conequest_seg: ConeQuest's cones, outlined.
    """

    build: str
    pixel_m: float
    domars16k: ClassificationTaskConfig
    conequest_seg: SegmentationTaskConfig


@dataclass(kw_only=True)
class Config(PretrainedConfig):
    """One 48 m Mars-Bench benchmark: the pretrained run's values, and its tasks.

    Attributes:
        mars_bench_48m: The tasks and how their heads train.
    """

    mars_bench_48m: MarsBenchConfig
