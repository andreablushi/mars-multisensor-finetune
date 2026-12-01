"""The attentive probe, and the three models reading pretrained tokens through it."""

from swim.architecture.finetune_model import FinetunedModel
from swim.architecture.lora_model import LoRAModel
from swim.architecture.probe_model import AttentiveProbeModel

BenchmarkModel = AttentiveProbeModel | FinetunedModel | LoRAModel
