"""What the lava flow config holds: the pretrained run's values, and its own."""

from __future__ import annotations

from dataclasses import dataclass

from shared.configs.schema import PretrainedConfig


@dataclass
class LavaFlowQualitativeConfig:
    """Which lava flow queries are drawn beside what they retrieve, read by no score.

    Attributes:
        queries: How many reflector crops are drawn beside what they retrieve.
        top_k: How many crops each drawn query shows it retrieved.
        pooling: What the drawn queries are ranked by, "CLS", "GAP" or "GAP-surface".
    """

    queries: int
    top_k: int
    pooling: str


@dataclass
class LavaFlowConfig:
    """How the SHARAD crops of buried lava flows are retrieved and drawn.

    Attributes:
        build: The benchmark part the crops and verdicts are read from, published
            as <version>-<build>/dataset/.
        batch_size: How many crops one batch of the vector pass holds.
        patchsize: The patch size the model reads, per axis and instrument.
        qualitative: Which queries are drawn beside what they retrieve.
    """

    build: str
    batch_size: int
    patchsize: dict[str, dict[str, int]]
    qualitative: LavaFlowQualitativeConfig


@dataclass(kw_only=True)
class Config(PretrainedConfig):
    """One lava flow retrieval: the pretrained run's values, and how it retrieves.

    Attributes:
        lavaflow: How the SHARAD crops of buried lava flows are retrieved and drawn.
    """

    lavaflow: LavaFlowConfig
