"""AionPretrainer — high-throughput sovereign pretraining for ``AionLM``.

Supports both:
- In-memory flat NumPy token arrays (local/medium runs)
- Memory-mapped ``.bin`` uint16/uint32 shards (multi-billion-token GPU runs)

Features:
- Automatic ``bf16`` / ``fp16`` / ``fp32`` mixed precision (``bf16`` on Ampere+ GPUs)
- Decoupled AdamW (weight decay applied only to >=2D matrices, never norms/biases)
- Warmup + Cosine or WSD (Warmup-Stable-Decay) LR schedule
- Gradient accumulation and global L2 gradient clipping
- Optional ``torch.compile`` and DistributedDataParallel (``torchrun``)
- Atomic step/time checkpoints with exact mid-run resume
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .model import AionLM


@dataclass
class PretrainConfig:
    context_length: int = 512
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 1000
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    schedule: str = "cosine"           # "cosine" | "wsd"
    wsd_decay_frac: float = 0.2
    eval_every: int = 100
    eval_batches: int = 10
    checkpoint_every: int = 250
    log_every: int = 20
    precision: str = "auto"            # "auto" | "bf16" | "fp16" | "fp32"
    compile_model: bool = False
    grad_checkpoint: bool = False
    use_fsdp: bool = False
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _has_native_bf16() -> bool:
    """True only on hardware with native bf16 Tensor Cores (Ampere sm_80+)."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        major, _ = torch.cuda.get_device_capability()
        return major >= 8


def select_device_and_dtype(precision: str = "auto") -> tuple[torch.device, torch.dtype]:
    """Choose compute device and autocast dtype safely for this hardware."""
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{local_rank}")
        if precision == "bf16" or (precision == "auto" and _has_native_bf16()):
            return device, torch.bfloat16
        if precision == "fp16" or precision == "auto":
            return device, torch.float16
        return device, torch.float32
    device = torch.device("cpu")
    if precision == "bf16":
        return device, torch.bfloat16
    return device, torch.float32


def build_adamw(
    model: AionLM,
    *,
    lr: float,
    weight_decay: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
) -> torch.optim.AdamW:
    """Create AdamW applying weight decay only to >=2D projection matrices."""
    decay_params = []
    no_decay_params = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and not name.endswith("tok_emb.weight"):
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = any(p.is_cuda for p in decay_params + no_decay_params)
    try:
        return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=1e-8, fused=use_fused)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=1e-8)


def compute_lr(step: int, cfg: PretrainConfig) -> float:
    """Warmup + Cosine or WSD (Warmup-Stable-Decay) learning rate schedule."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.min_lr

    if cfg.schedule == "wsd":
        decay_steps = max(1, int(cfg.max_steps * cfg.wsd_decay_frac))
        decay_start = max(cfg.warmup_steps, cfg.max_steps - decay_steps)
        if step < decay_start:
            return cfg.learning_rate
        progress = (step - decay_start) / max(1, cfg.max_steps - decay_start)
        return cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * (1.0 - progress)

    # Cosine decay
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


class TokenStream:
    """Deterministic contiguous chunk sampler over a flat array or memmap shard(s)."""

    def __init__(
        self,
        tokens: np.ndarray | list[Path],
        context_length: int,
        *,
        dtype: str = "uint32",
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.context_length = context_length
        self.rank = rank
        self.world_size = world_size
        self.rng = np.random.default_rng(seed + rank * 1009)

        if isinstance(tokens, (list, tuple)):
            np_dtype = np.uint16 if dtype == "uint16" else np.uint32
            self._arrays = [np.memmap(str(p), dtype=np_dtype, mode="r") for p in tokens]
        else:
            arr = np.asarray(tokens)
            self._arrays = [arr]

        self._usable = [max(0, len(a) - context_length - 1) for a in self._arrays]
        self.total_tokens = int(sum(len(a) for a in self._arrays))
        if sum(self._usable) <= 0:
            raise ValueError(
                f"token stream too short ({self.total_tokens} tokens) for "
                f"context_length={context_length}"
            )
        weights = np.array(self._usable, dtype=np.float64)
        self._shard_probs = weights / weights.sum()

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.context_length), dtype=np.int64)
        ys = np.empty((batch_size, self.context_length), dtype=np.int64)
        for i in range(batch_size):
            if len(self._arrays) == 1:
                si = 0
            else:
                si = int(self.rng.choice(len(self._arrays), p=self._shard_probs))
            arr = self._arrays[si]
            start = int(self.rng.integers(0, self._usable[si]))
            chunk = arr[start : start + self.context_length + 1]
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


class AionPretrainer:
    """Sovereign pretraining loop for ``AionLM``."""

    def __init__(
        self,
        model: AionLM,
        train_stream: TokenStream,
        val_stream: TokenStream | None = None,
        config: PretrainConfig | None = None,
        *,
        checkpoint_dir: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = config or PretrainConfig()
        auto_dev, self.amp_dtype = select_device_and_dtype(self.cfg.precision)
        self.device = device or auto_dev
        self.use_ddp = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.use_ddp else 0
        self.is_master = self.rank == 0

        self.raw_model = model.to(self.device)
        self.raw_model.grad_checkpoint = bool(self.cfg.grad_checkpoint)
        self.model: torch.nn.Module = self.raw_model
        if self.cfg.compile_model and hasattr(torch, "compile") and not self.cfg.use_fsdp:
            self.model = torch.compile(self.model)
        if self.use_ddp:
            if self.cfg.use_fsdp:
                from functools import partial
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
                from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
                from .model import AionBlock
                auto_wrap = partial(
                    transformer_auto_wrap_policy, transformer_layer_cls={AionBlock}
                )
                self.model = FSDP(
                    self.model,
                    auto_wrap_policy=auto_wrap,
                    device_id=self.device.index if self.device.type == "cuda" else None,
                    use_orig_params=True,
                )
            else:
                self.model = torch.nn.parallel.DistributedDataParallel(
                    self.model, device_ids=[self.device.index] if self.device.type == "cuda" else None
                )

        self.train_stream = train_stream
        self.val_stream = val_stream
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        opt_target = self.model if (self.use_ddp and self.cfg.use_fsdp) else self.raw_model
        self.optimizer = build_adamw(
            opt_target,
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            beta1=self.cfg.beta1,
            beta2=self.cfg.beta2,
        )
        self.use_scaler = self.device.type == "cuda" and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

    def _autocast(self):
        if self.device.type == "cuda" and self.amp_dtype in (torch.bfloat16, torch.float16):
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        if self.device.type == "cpu" and self.amp_dtype == torch.bfloat16:
            return torch.amp.autocast("cpu", dtype=torch.bfloat16)
        return nullcontext()

    def _save_checkpoint(self, step: int, metrics: dict) -> None:
        if not self.is_master or self.checkpoint_dir is None:
            return
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint_dir / f"latest.tmp.{step}"
        dst = self.checkpoint_dir / "latest.pt"
        payload = {
            "step": step,
            "model_state": self.raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.cfg.to_dict(),
            "model_config": self.raw_model.cfg.to_dict(),
        }
        torch.save(payload, tmp)
        os.replace(tmp, dst)

    def load_checkpoint(self) -> int:
        """Restore ``latest.pt`` if present and return the resumed step."""
        if self.checkpoint_dir is None:
            return 0
        ckpt = self.checkpoint_dir / "latest.pt"
        if not ckpt.is_file():
            return 0
        data = torch.load(ckpt, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(data["model_state"])
        self.optimizer.load_state_dict(data["optimizer_state"])
        return int(data.get("step", 0))

    @torch.inference_mode()
    def evaluate(self) -> tuple[float, float]:
        """Return ``(val_loss, val_perplexity)`` on ``val_stream``."""
        if self.val_stream is None:
            return 0.0, 0.0
        self.model.eval()
        losses = []
        for _ in range(self.cfg.eval_batches):
            x, y = self.val_stream.sample_batch(self.cfg.batch_size)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self._autocast():
                _, loss = self.model(x, targets=y)
            losses.append(float(loss.item()))
        self.model.train()
        mean_loss = float(np.mean(losses)) if losses else 0.0
        ppl = math.exp(min(mean_loss, 20.0))
        return mean_loss, ppl

    def train(self, *, resume: bool = False, progress_fn=None) -> dict:
        """Run pretraining and return a complete metrics dict."""
        torch.manual_seed(self.cfg.seed + self.rank)
        start_step = self.load_checkpoint() if resume else 0

        self.model.train()
        loss_history: list[float] = []
        val_loss_history: list[float] = []
        tokens_per_step = (
            self.cfg.batch_size * self.cfg.context_length * self.cfg.grad_accum_steps
        )
        t0 = time.monotonic()
        tokens_processed = start_step * tokens_per_step
        last_val_loss: float | None = None
        last_val_ppl: float | None = None

        for step in range(start_step, self.cfg.max_steps):
            lr = compute_lr(step, self.cfg)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for micro in range(self.cfg.grad_accum_steps):
                x, y = self.train_stream.sample_batch(self.cfg.batch_size)
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                sync_ctx = (
                    self.model.no_sync()
                    if (self.use_ddp and micro < self.cfg.grad_accum_steps - 1)
                    else nullcontext()
                )
                with sync_ctx:
                    with self._autocast():
                        _, loss = self.model(x, targets=y)
                        scaled_loss = loss / self.cfg.grad_accum_steps
                    if self.use_scaler:
                        self.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                step_loss += float(loss.item()) / self.cfg.grad_accum_steps

            if self.use_scaler:
                self.scaler.unscale_(self.optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.grad_clip)
            )
            if self.use_scaler:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            loss_history.append(step_loss)
            tokens_processed += tokens_per_step

            if (
                self.val_stream is not None
                and self.cfg.eval_every > 0
                and ((step + 1) % self.cfg.eval_every == 0 or step + 1 == self.cfg.max_steps)
            ):
                last_val_loss, last_val_ppl = self.evaluate()
                val_loss_history.append(last_val_loss)

            if (
                self.checkpoint_dir is not None
                and self.cfg.checkpoint_every > 0
                and ((step + 1) % self.cfg.checkpoint_every == 0 or step + 1 == self.cfg.max_steps)
            ):
                self._save_checkpoint(
                    step + 1,
                    {"step_loss": step_loss, "val_loss": last_val_loss, "lr": lr},
                )

            if progress_fn and ((step + 1) % max(1, self.cfg.log_every) == 0 or step + 1 == self.cfg.max_steps):
                elapsed = max(1e-6, time.monotonic() - t0)
                tps = (tokens_processed - start_step * tokens_per_step) / elapsed
                progress_fn(
                    (step + 1) / max(1, self.cfg.max_steps),
                    f"step {step + 1}/{self.cfg.max_steps} loss={step_loss:.4f} lr={lr:.2e} {tps:.0f} tok/s",
                )

        elapsed = time.monotonic() - t0
        return {
            "stage": "pretrain",
            "steps": self.cfg.max_steps,
            "final_loss": round(loss_history[-1], 6) if loss_history else 0.0,
            "initial_loss": round(loss_history[0], 6) if loss_history else 0.0,
            "final_val_loss": round(last_val_loss, 6) if last_val_loss is not None else None,
            "final_val_perplexity": round(last_val_ppl, 4) if last_val_ppl is not None else None,
            "loss_history": [round(v, 5) for v in loss_history],
            "val_loss_history": [round(v, 5) for v in val_loss_history],
            "tokens_processed": int(tokens_processed),
            "tokens_per_sec": round(
                (tokens_processed - start_step * tokens_per_step) / max(1e-6, elapsed), 2
            ),
            "training_time_s": round(elapsed, 3),
            "param_count": self.raw_model.param_count(),
            "device": str(self.device),
            "precision": str(self.amp_dtype),
        }
