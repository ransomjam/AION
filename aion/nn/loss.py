"""Loss functions for AION neural network training.

Each loss function takes ``predictions`` (a ``Tensor``) and ``targets`` (a
plain NumPy array or Python sequence) and returns a **scalar ``Tensor``**.
The caller calls ``.backward()`` on the returned tensor to propagate gradients.

Loss functions are ``Module`` subclasses so they participate in the same
``forward()`` contract, but they have no trainable parameters.

Implemented losses
------------------
CrossEntropyLoss  — numerically stable log-softmax + NLL; for classification
MSELoss           — mean squared error; for regression
BCELoss           — binary cross-entropy; for binary / multi-label tasks
"""

from __future__ import annotations

import numpy as np

from aion import backend
from aion.backend import xp

from .module import Module
from .ops import log_softmax
from .tensor import Tensor


class CrossEntropyLoss(Module):
    """Numerically stable cross-entropy for multi-class classification.

    Combines log-softmax and negative log-likelihood in a single operation to
    avoid computing softmax and log separately (which is numerically unstable).

    Parameters
    ----------
    ignore_index:
        Optional target label value to exclude from loss and gradient
        computation (e.g. ``-100`` for masking prompt tokens during chat SFT).
    """

    def __init__(self, ignore_index: int | None = None) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, predictions: Tensor, targets) -> Tensor:  # type: ignore[override]
        targets_np = np.asarray(targets, dtype=np.intp)
        batch = targets_np.shape[0]
        lsm = log_softmax(predictions, axis=-1)

        if self.ignore_index is None:
            rows = backend.as_index(np.arange(batch))
            cols = backend.as_index(targets_np)
            nll_data = -lsm.data[rows, cols]
            loss_val = nll_data.mean()

            out = Tensor(loss_val)
            if lsm.requires_grad:
                out.requires_grad = True
                def _backward() -> None:
                    g = xp.zeros_like(lsm.data)
                    g[rows, cols] = -1.0 / batch
                    if lsm.grad is None:
                        lsm.grad = xp.zeros_like(lsm.data)
                    lsm.grad += out.grad * g
                out._backward = _backward
                out._inputs = (lsm,)
            return out

        valid_mask = targets_np != self.ignore_index
        valid_idx = np.nonzero(valid_mask)[0]
        n_valid = int(valid_idx.shape[0])
        if n_valid == 0:
            out = Tensor(xp.asarray(0.0, dtype=lsm.data.dtype))
            if lsm.requires_grad:
                out.requires_grad = True
                def _backward_zero() -> None:
                    if lsm.grad is None:
                        lsm.grad = xp.zeros_like(lsm.data)
                out._backward = _backward_zero
                out._inputs = (lsm,)
            return out

        rows = backend.as_index(valid_idx)
        cols = backend.as_index(targets_np[valid_idx])
        nll_data = -lsm.data[rows, cols]
        loss_val = nll_data.mean()

        out = Tensor(loss_val)
        if lsm.requires_grad:
            out.requires_grad = True
            def _backward_masked() -> None:
                g = xp.zeros_like(lsm.data)
                g[rows, cols] = -1.0 / n_valid
                if lsm.grad is None:
                    lsm.grad = xp.zeros_like(lsm.data)
                lsm.grad += out.grad * g
            out._backward = _backward_masked
            out._inputs = (lsm,)
        return out


class MSELoss(Module):
    """Mean squared error: mean((predictions - targets)^2).

    Parameters
    ----------
    predictions:
        Predicted values, any shape.
    targets:
        Target values, same shape as ``predictions``.  Not a ``Tensor``.
    """

    def forward(self, predictions: Tensor, targets) -> Tensor:  # type: ignore[override]
        targets = backend.asarray(targets, dtype=np.float64)
        diff_data = predictions.data - targets
        loss_val = xp.mean(diff_data ** 2)
        n = predictions.data.size

        out = Tensor(loss_val)
        if predictions.requires_grad:
            out.requires_grad = True
            def _backward() -> None:
                g = out.grad * (2.0 / n) * diff_data
                if predictions.grad is None:
                    predictions.grad = xp.zeros_like(predictions.data)
                predictions.grad += g
            out._backward = _backward
            out._inputs = (predictions,)
        return out


class BCELoss(Module):
    """Binary cross-entropy: -mean(y*log(p) + (1-y)*log(1-p)).

    Expects ``predictions`` to be probabilities in (0, 1) — apply ``Sigmoid``
    before this loss.

    Parameters
    ----------
    predictions:
        Predicted probabilities, any shape.
    targets:
        Binary targets (0 or 1), same shape.  Not a ``Tensor``.
    """

    _EPS = 1e-12

    def forward(self, predictions: Tensor, targets) -> Tensor:  # type: ignore[override]
        targets = backend.asarray(targets, dtype=np.float64)
        p = xp.clip(predictions.data, self._EPS, 1.0 - self._EPS)
        loss_val = -xp.mean(
            targets * xp.log(p) + (1.0 - targets) * xp.log(1.0 - p)
        )
        n = predictions.data.size

        out = Tensor(loss_val)
        if predictions.requires_grad:
            out.requires_grad = True
            def _backward() -> None:
                g = out.grad * (-(targets / p) + (1.0 - targets) / (1.0 - p)) / n
                if predictions.grad is None:
                    predictions.grad = xp.zeros_like(predictions.data)
                predictions.grad += g
            out._backward = _backward
            out._inputs = (predictions,)
        return out
