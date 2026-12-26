"""aion.engine — 100% first-party sovereign AION language model architecture and training engine.

Provides:
- ``AionLM`` / ``AionLMConfig``: modern decoder-only transformer (RMSNorm, RoPE,
  GQA with QK-Norm & FlashAttention, SwiGLU, KV cache)
- ``AionModelStore``: zero-pickle device-neutral persistence in project ``models/``
- ``AionGenerator``: KV-cached streaming generator compatible with ``aion.inference``
- ``AionPretrainer``: bf16/fp16/fp32 pretraining with WSD/cosine schedules & DDP
- ``SFTTrainer`` & ``DPOTrainer``: assistant-masked chat SFT and preference alignment
"""

from .config import AionLMConfig, PRESETS, preset_config
from .generator import AionGenerator
from .model import AionLM, GroupedQueryAttention, RMSNorm, RotaryEmbedding, SwiGLU, TorchKVCache
from .posttrain import (
    DPOConfig,
    DPOPair,
    DPOTrainer,
    IGNORE_INDEX,
    SFTConfig,
    SFTExample,
    SFTTrainer,
    compute_grpo_advantages,
)
from .pretrain import AionPretrainer, PretrainConfig, TokenStream
from .store import ARCHITECTURE, AionModelNotFound, AionModelStore

__all__ = [
    "ARCHITECTURE",
    "AionLMConfig", "PRESETS", "preset_config",
    "AionLM", "RMSNorm", "RotaryEmbedding", "GroupedQueryAttention", "SwiGLU", "TorchKVCache",
    "AionModelStore", "AionModelNotFound",
    "AionGenerator",
    "PretrainConfig", "TokenStream", "AionPretrainer",
    "IGNORE_INDEX", "SFTConfig", "SFTExample", "SFTTrainer",
    "DPOConfig", "DPOPair", "DPOTrainer", "compute_grpo_advantages",
]
