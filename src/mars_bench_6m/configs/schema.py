"""What the 6 m Mars-Bench config holds: the pretrained run's values, and its own."""

from __future__ import annotations

from dataclasses import dataclass

from shared.configs.schema import (
    ClassificationFinetuneConfig,
    ImageEvaluateConfig,
    ImageFinetuneConfig,
    PretrainedConfig,
    SegmentationFinetuneConfig,
)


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
class ClassificationTaskConfig:
    """One task naming an image's class.

    Attributes:
        classes: How many classes it has.
        channels: The image channels read as observations of one sample.
        finetune: How its heads train.
        evaluate: How its heads are measured.
    """

    classes: int
    channels: list[int]
    finetune: ClassificationFinetuneConfig
    evaluate: ImageEvaluateConfig


@dataclass
class SegmentationTaskConfig:
    """One task naming each pixel's class.

    Attributes:
        classes: How many classes it has.
        channels: The image channels read as observations of one sample.
        probe: Its heads' decoder.
        finetune: How its heads train.
        evaluate: How its heads are measured.
    """

    classes: int
    channels: list[int]
    probe: UNetFormerConfig
    finetune: SegmentationFinetuneConfig
    evaluate: ImageEvaluateConfig


@dataclass
class DetectionTaskConfig:
    """One task boxing an image's objects.

    Attributes:
        classes: How many object categories it has.
        channels: The image channels read as observations of one sample.
        finetune: How its heads train.
        evaluate: How its heads are measured.
    """

    classes: int
    channels: list[int]
    finetune: ImageFinetuneConfig
    evaluate: ImageEvaluateConfig


TaskConfig = ClassificationTaskConfig | SegmentationTaskConfig | DetectionTaskConfig


@dataclass
class MarsBenchConfig:
    """What the 6 m tasks read and how their heads train.

    Attributes:
        build: The benchmark part the tasks are read from.
        pixel_m: The ground side of one pixel, in metres.
        clip_percentiles: The percentiles an image is clipped at.
        domars16k: DoMars16k's landforms.
        change_cls_ctx: Whether the ground changed between two images.
        conequest_seg: ConeQuest's cones, outlined.
        mmls: Landslides.
        conequest_det: ConeQuest's cones, boxed.
        dust_devil_det: Dust devils, boxed.
    """

    build: str
    pixel_m: float
    clip_percentiles: list[float]
    domars16k: ClassificationTaskConfig
    change_cls_ctx: ClassificationTaskConfig
    conequest_seg: SegmentationTaskConfig
    mmls: SegmentationTaskConfig
    conequest_det: DetectionTaskConfig
    dust_devil_det: DetectionTaskConfig


@dataclass(kw_only=True)
class Config(PretrainedConfig):
    """One 6 m Mars-Bench benchmark: the pretrained run's values, and its tasks.

    Attributes:
        mars_bench_6m: The tasks and how their heads train.
    """

    mars_bench_6m: MarsBenchConfig
