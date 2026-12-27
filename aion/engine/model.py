"""AionLM — 100% first-party AION decoder-only transformer (aion-lm-v1).

Written from scratch on top of PyTorch tensor/kernel primitives (``bf16``
autocast + FlashAttention via ``scaled_dot_product_attention``), with zero
third-party model code or external weights.

Architecture:
- Token embedding (weight-tied with output head by default)
- Pre-norm RMSNorm
- Grouped-Query Attention (GQA) with RoPE and QK-Norm
- SwiGLU feed-forward network
- Incremental per-layer KV cache for O(1)-per-step autoregressive decoding
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .config import AionLMConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        norm = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cos/sin tables supporting arbitrary decode offsets."""

    def __init__(self, d_head: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        self.d_head = d_head
        self.theta = float(theta)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [seq_len, d_head // 2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply RoPE to ``x`` of shape ``[batch, heads, seq_len, d_head]``."""
        seq_len = x.shape[2]
        needed = offset + seq_len
        if needed > self.cos_cached.shape[0]:
            self._build_cache(needed)
        cos = self.cos_cached[offset:needed].to(dtype=x.dtype, device=x.device)
        sin = self.sin_cached[offset:needed].to(dtype=x.dtype, device=x.device)
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, d_head // 2]
        sin = sin.unsqueeze(0).unsqueeze(0)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class TorchKVCache:
    """Per-layer Key/Value cache for fast incremental autoregressive decoding."""

    def __init__(self) -> None:
        self._layers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def seq_len(self) -> int:
        if not self._layers:
            return 0
        return int(next(iter(self._layers.values()))[0].shape[2])

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self._layers:
            k_prev, v_prev = self._layers[layer_idx]
            k_all = torch.cat([k_prev, k_new], dim=2)
            v_all = torch.cat([v_prev, v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new
        self._layers[layer_idx] = (k_all, v_all)
        return k_all, v_all

    def reset(self) -> None:
        self._layers.clear()


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE, optional QK-Norm, and SDPA."""

    def __init__(self, cfg: AionLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.d_head = cfg.d_head
        self.dropout = cfg.dropout

        self.w_q = nn.Linear(cfg.d_model, cfg.n_heads * self.d_head, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.d_head, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.d_head, bias=False)
        self.w_o = nn.Linear(cfg.n_heads * self.d_head, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.d_head, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.d_head, eps=cfg.rms_norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: TorchKVCache | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        past_len = 0
        if kv_cache is not None and self.layer_idx in kv_cache._layers:
            past_len = int(kv_cache._layers[self.layer_idx][0].shape[2])

        q = rope.apply(q, offset=past_len)
        k = rope.apply(k, offset=past_len)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        # Expand KV heads to match query heads for SDPA
        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        drop_p = self.dropout if self.training else 0.0
        if past_len == 0:
            # Prefill or training: standard FlashAttention causal kernel
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=drop_p, is_causal=True
            )
        elif T == 1:
            # Incremental single-token decode: attends to all cached + current keys
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=0.0, is_causal=False
            )
        else:
            # Multi-token continuation on top of an existing KV cache
            total_k = k_exp.shape[2]
            q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)
        return self.w_o(y)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer, 2020): W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class AionBlock(nn.Module):
    """One pre-norm transformer block: RMSNorm -> GQA -> residual -> RMSNorm -> SwiGLU -> residual."""

    def __init__(self, cfg: AionLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: TorchKVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), rope, kv_cache=kv_cache))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class AionLM(nn.Module):
    """AION sovereign decoder-only language model (``aion-lm-v1``)."""

    def __init__(self, cfg: AionLMConfig, seed: int | None = None) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.grad_checkpoint = False

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(
            cfg.d_head, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta
        )
        self.blocks = nn.ModuleList(
            [AionBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights(seed=seed)

    def _init_weights(self, seed: int | None = None) -> None:
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.n_layers)

        with torch.no_grad():
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std, generator=gen)
            if not self.cfg.tie_weights:
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=std, generator=gen)
            for name, mod in self.named_modules():
                if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                    s = residual_std if name.endswith(("w_o", "w_down")) else std
                    nn.init.normal_(mod.weight, mean=0.0, std=s, generator=gen)
                elif isinstance(mod, RMSNorm):
                    nn.init.ones_(mod.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        kv_cache: TorchKVCache | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute logits (and optional masked cross-entropy loss).

        Parameters
        ----------
        input_ids:
            LongTensor of shape ``[batch, seq_len]``.
        targets:
            Optional LongTensor of shape ``[batch, seq_len]``. Positions set to
            ``ignore_index`` (default ``-100``) are excluded from the loss.
        kv_cache:
            Optional ``TorchKVCache`` for incremental decoding.
        """
        x = self.tok_emb(input_ids)
        use_ckpt = self.grad_checkpoint and self.training and kv_cache is None
        for block in self.blocks:
            if use_ckpt:
                x = _grad_checkpoint(block, x, self.rope, None, use_reentrant=False)
            else:
                x = block(x, self.rope, kv_cache=kv_cache)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    def param_count(self) -> int:
        """Count unique trainable parameters (respecting weight tying)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def resize_vocab(self, new_vocab_size: int, seed: int = 42) -> None:
        """Expand embedding/head rows cleanly when adding special chat tokens."""
        old_size = self.cfg.vocab_size
        if new_vocab_size == old_size:
            return
        if new_vocab_size < old_size:
            raise ValueError(f"cannot shrink vocab from {old_size} to {new_vocab_size}")

        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        new_emb = nn.Embedding(new_vocab_size, self.cfg.d_model, device=device, dtype=dtype)
        with torch.no_grad():
            new_emb.weight[:old_size].copy_(self.tok_emb.weight)
            # Initialize newly added tokens near the existing mean embedding
            mean_vec = self.tok_emb.weight.mean(dim=0, keepdim=True)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(
                (new_vocab_size - old_size, self.cfg.d_model), generator=gen
            ).to(device=device, dtype=dtype) * 0.01
            new_emb.weight[old_size:].copy_(mean_vec + noise)
        self.tok_emb = new_emb

        if self.cfg.tie_weights:
            self.lm_head = nn.Linear(
                self.cfg.d_model, new_vocab_size, bias=False, device=device, dtype=dtype
            )
            self.lm_head.weight = self.tok_emb.weight
        else:
            old_head = self.lm_head.weight
            new_head = nn.Linear(
                self.cfg.d_model, new_vocab_size, bias=False, device=device, dtype=dtype
            )
            with torch.no_grad():
                new_head.weight[:old_size].copy_(old_head)
                new_head.weight[old_size:].zero_()
            self.lm_head = new_head
        self.cfg.vocab_size = new_vocab_size
