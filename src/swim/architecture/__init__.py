"""The attentive probe, and the two models reading pretrained tokens through it."""

from swim.architecture.finetune_model import FinetunedModel
from swim.architecture.probe_model import AttentiveProbeModel

BenchmarkModel = AttentiveProbeModel | FinetunedModel
