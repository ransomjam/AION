"""Positional encoding modules.

Positional encodings inject sequence-order information into token embeddings.
Without them, attention is permutation-invariant and cannot distinguish
"the cat sat" from "sat the cat".

Three strategies are provided:

SinusoidalPE (no parameters)
    Fixed sinusoidal encoding from Vaswani et al. (2017).  Precomputes a
    ``[max_len, d_model]`` table at construction.  ``forward(x)`` adds the
    slice ``PE[:seq_len]`` to ``x``.  No gradient flows through PE — it is a
    constant addition.  Appropriate for Transformer encoder/decoder.

LearnedPE (has parameters)
    A ``Parameter`` of shape ``[max_len, d_model]``, initialised from
    sinusoidal values so training starts from a sensible prior.  ``forward(x)``
    adds ``PE[:seq_len]`` to ``x``.  Gradient flows through PE — positions are
    learned.  Used by BERT-style models.

RotaryPE (stub — implementation deferred)
    Rotary Position Embedding (Su et al., 2021).  RoPE encodes position by
    rotating Q and K vectors rather than adding to embeddings; it interacts
    with the attention score computation directly and requires a ``rotate_half``
    op.  The interface is defined here so the Transformer milestone can
    implement it without architectural changes.  Calling ``forward`` raises
    ``NotImplementedError``.
"""

from __future__ import annotations

import numpy as np

from aion.nn.module import Module
from aion.nn.ops import add
from aion.nn.parameter import Parameter
from aion.nn.tensor import Tensor


def _sinusoidal_table(max_len: int, d_model: int) -> np.ndarray:
    """Compute the sinusoidal PE table of shape ``[max_len, d_model]``."""
    pos = np.arange(max_len)[:, np.newaxis]          # [max_len, 1]
    i = np.arange(0, d_model, 2)[np.newaxis, :]      # [1, d_model/2]
    angles = pos / np.power(10000.0, i / d_model)    # [max_len, d_model/2]
    table = np.zeros((max_len, d_model))
    table[:, 0::2] = np.sin(angles)
    table[:, 1::2] = np.cos(angles[:, : d_model // 2])
    return table


class SinusoidalPE(Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    No trainable parameters.  The encoding table is precomputed at
    construction and never updated.

    Parameters
    ----------
    d_model:
        Embedding dimensionality.  Must match the model's ``d_model``.
    max_len:
        Maximum sequence length the table is precomputed for.
    """

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        # Store as plain ndarray — not a Parameter; not differentiable.
        object.__setattr__(self, "_table", _sinusoidal_table(max_len, d_model))

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Add positional encoding to ``x``.

        Parameters
        ----------
        x:
            Input of shape ``[batch, seq_len, d_model]``.
        offset:
            Starting position index (non-zero during KV-cached decoding).
        """
        seq_len = x.shape[1]
        pe = Tensor(self._table[offset : offset + seq_len], requires_grad=False)
        return add(x, pe)

    def __repr__(self) -> str:
        return f"SinusoidalPE(d_model={self.d_model}, max_len={self.max_len})"


class LearnedPE(Module):
    """Learned positional encoding.

    A trainable ``Parameter`` of shape ``[max_len, d_model]``, initialised
    from sinusoidal values so training starts from a sensible prior.

    Parameters
    ----------
    d_model:
        Embedding dimensionality.
    max_len:
        Maximum sequence length.
    """

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.pe = Parameter(_sinusoidal_table(max_len, d_model), name="pe")

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Add learned positional encoding to ``x`` starting at position ``offset``."""
        from aion.nn.ops import embedding_lookup
        seq_len = x.shape[1]
        ids = np.arange(offset, offset + seq_len, dtype=np.intp)
        pe_slice = embedding_lookup(self.pe, ids)   # [seq_len, d_model]
        return add(x, pe_slice)

    def __repr__(self) -> str:
        return f"LearnedPE(d_model={self.d_model}, max_len={self.max_len})"


class RotaryPE(Module):
    """Rotary Position Embedding (Su et al., 2021).

    Rotates adjacent even/odd pairs along the final ``d_head`` axis by
    position-dependent frequencies so Q·K inner products depend strictly on
    relative position ``(m - n)``.  Supports arbitrary leading dimensions
    (``[..., seq_len, d_head]``) and ``offset`` for KV-cached decoding.
    """

    def __init__(self, d_head: int, max_len: int = 4096, base: float = 10000.0) -> None:
        if d_head <= 0 or d_head % 2 != 0:
            raise ValueError(f"d_head must be a positive even integer, got {d_head}")
        super().__init__()
        self.d_head = d_head
        self.max_len = max_len
        self.base = float(base)
        cos_t, sin_t = self._build_cache(max_len)
        object.__setattr__(self, "_cos", cos_t)
        object.__setattr__(self, "_sin", sin_t)

    def _build_cache(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        inv_freq = 1.0 / np.power(
            self.base, np.arange(0, self.d_head, 2, dtype=np.float64) / self.d_head
        )
        pos = np.arange(length, dtype=np.float64)[:, np.newaxis]
        freqs = pos * inv_freq[np.newaxis, :]           # [length, d_head // 2]
        return np.cos(freqs), np.sin(freqs)

    def _ensure_len(self, needed: int) -> None:
        if needed > self._cos.shape[0]:
            cos_t, sin_t = self._build_cache(needed)
            object.__setattr__(self, "_cos", cos_t)
            object.__setattr__(self, "_sin", sin_t)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Apply rotary embedding along axis -2 (seq) and -1 (d_head)."""
        from aion import backend
        from aion.backend import xp
        from aion.nn.tensor import is_grad_enabled

        seq_len = x.shape[-2]
        if x.shape[-1] != self.d_head:
            raise ValueError(
                f"RotaryPE expected last dim {self.d_head}, got {x.shape[-1]}"
            )
        self._ensure_len(offset + seq_len)

        cos = backend.asarray(self._cos[offset : offset + seq_len], dtype=x.data.dtype)
        sin = backend.asarray(self._sin[offset : offset + seq_len], dtype=x.data.dtype)
        view_shape = (1,) * (x.ndim - 2) + (seq_len, self.d_head // 2)
        cos = cos.reshape(view_shape)
        sin = sin.reshape(view_shape)

        x_even = x.data[..., 0::2]
        x_odd = x.data[..., 1::2]
        out_data = xp.empty_like(x.data)
        out_data[..., 0::2] = x_even * cos - x_odd * sin
        out_data[..., 1::2] = x_even * sin + x_odd * cos

        needs = is_grad_enabled() and x.requires_grad
        out = Tensor(out_data, requires_grad=needs, dtype=x.data.dtype)
        if needs:
            def _backward() -> None:
                g = out.grad
                g_even = g[..., 0::2]
                g_odd = g[..., 1::2]
                dx = xp.empty_like(g)
                dx[..., 0::2] = g_even * cos + g_odd * sin
                dx[..., 1::2] = -g_even * sin + g_odd * cos
                if x.grad is None:
                    x.grad = xp.zeros_like(x.data)
                x.grad += dx
            out._backward = _backward
            out._inputs = (x,)
        return out

    def __repr__(self) -> str:
        return f"RotaryPE(d_head={self.d_head}, max_len={self.max_len}, base={self.base})"
