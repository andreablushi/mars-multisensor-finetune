"""The models every protocol trains over a pretrained model, and their heads."""

from shared.architecture.protocols import FinetunedModel, FrozenModel

BenchmarkModel = FrozenModel | FinetunedModel
