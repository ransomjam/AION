"""AionLMConfig — modern sovereign decoder-only architecture configuration.

Defines AION's first-party language model family (``aion-lm-v1``):
- RMSNorm (pre-norm)
- Rotary Position Embeddings (RoPE)
- Grouped-Query Attention (GQA) with QK-Norm and FlashAttention (SDPA)
- SwiGLU Feed-Forward Network
- Weight-tied LM head (optional)

Named presets span from local CPU smoke/demo models (``nano``) up to
multi-GPU flagship runs (``flagship``, ~1.2B parameters), all trained 100%
from random initialization using AION's own tokenizer and data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class AionLMConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 704
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_weights: bool = True
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AionLMConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})

    def validate(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        d_head = self.d_model // self.n_heads
        if d_head % 2 != 0:
            raise ValueError(f"d_head ({d_head}) must be even for RoPE")
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def estimate_params(self) -> int:
        """Analytical parameter count matching ``AionLM.param_count()``."""
        emb = self.vocab_size * self.d_model
        q_proj = self.d_model * self.d_model
        kv_proj = 2 * self.d_model * (self.n_kv_heads * self.d_head)
        o_proj = self.d_model * self.d_model
        qk = (2 * self.d_head) if self.qk_norm else 0
        attn = q_proj + kv_proj + o_proj + qk
        ffn = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model
        per_layer = attn + ffn + norms
        final_norm = self.d_model
        head = 0 if self.tie_weights else (self.vocab_size * self.d_model)
        return emb + self.n_layers * per_layer + final_norm + head


# ── Named sovereign presets ───────────────────────────────────────────────────
PRESETS: dict[str, dict] = {
    # ~2.2M params — instant local CPU smoke test and live chat demo
    "nano": {
        "d_model": 192,
        "n_layers": 4,
        "n_heads": 6,
        "n_kv_heads": 2,
        "d_ff": 512,
        "max_seq_len": 512,
        "rope_theta": 10000.0,
        "qk_norm": True,
        "tie_weights": True,
    },
    # ~18M params — edge / laptop / Camtinel offline specialist
    "micro": {
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "n_kv_heads": 2,
        "d_ff": 1024,
        "max_seq_len": 1024,
        "rope_theta": 10000.0,
        "qk_norm": True,
        "tie_weights": True,
    },
    # ~48M params — AION-0.2-Free: sweet spot for free Kaggle T4 x2 (12h) / Colab
    "medium": {
        "d_model": 512,
        "n_layers": 12,
        "n_heads": 8,
        "n_kv_heads": 4,
        "d_ff": 1408,
        "max_seq_len": 1024,
        "rope_theta": 10000.0,
        "qk_norm": True,
        "tie_weights": True,
    },
    # ~155M params — AION-0.2: first genuinely conversational from-scratch model
    # (~$35-$100 on 1x H100 / 4x 4090 over 3B-6B tokens)
    "small": {
        "d_model": 768,
        "n_layers": 16,
        "n_heads": 12,
        "n_kv_heads": 4,
        "d_ff": 2048,
        "max_seq_len": 2048,
        "rope_theta": 10000.0,
        "qk_norm": True,
        "tie_weights": True,
    },
    # ~500M params — AION-1.0 Base: high-capability sovereign assistant
    "base": {
        "d_model": 1280,
        "n_layers": 22,
        "n_heads": 20,
        "n_kv_heads": 4,
        "d_ff": 3456,
        "max_seq_len": 4096,
        "rope_theta": 50000.0,
        "qk_norm": True,
        "tie_weights": True,
    },
    # ~1.2B params — AION-1.0 Flagship: competitive local sovereign model
    "flagship": {
        "d_model": 2048,
        "n_layers": 24,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 5504,
        "max_seq_len": 8192,
        "rope_theta": 500000.0,
        "qk_norm": True,
        "tie_weights": True,
    },
}


def preset_config(name: str, *, vocab_size: int, **overrides) -> AionLMConfig:
    """Build an ``AionLMConfig`` from a named preset plus optional overrides."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    params = {**PRESETS[name], "vocab_size": vocab_size, **overrides}
    cfg = AionLMConfig.from_dict(params)
    cfg.validate()
    return cfg
