"""The attentive probe, and the three models reading pretrained tokens through it."""

from architecture.finetune_model import FinetunedModel
from architecture.lora_model import LoRAModel
from architecture.probe_model import AttentiveProbeModel

BenchmarkModel = AttentiveProbeModel | FinetunedModel | LoRAModel
