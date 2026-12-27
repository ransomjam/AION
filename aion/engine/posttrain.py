"""Sovereign Post-Training for ``AionLM``: Masked Chat SFT, DPO, and GRPO utilities.

1. ``SFTTrainer``:
   Supervised Fine-Tuning on multi-turn conversations where prompt tokens
   (system, user, tool results) are masked with ``ignore_index = -100`` so the
   model learns strictly to produce high-quality assistant turns and emit
   ``<|eot|>`` when done.

2. ``DPOTrainer``:
   Direct Preference Optimization (Rafailov et al., 2023) using a frozen copy
   of the SFT policy as reference.  Optimizes assistant-only log-likelihood
   ratios on ``(prompt, chosen, rejected)`` preference pairs without needing a
   separate reward model.

3. ``compute_grpo_advantages``:
   Group Relative Policy Optimization advantage normalization for verifiable
   rewards (math, code tests, structured cybersecurity triage).
"""

from __future__ import annotations

import copy
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import AionLM
from .pretrain import build_adamw, select_device_and_dtype

IGNORE_INDEX = -100


# ── SFT ───────────────────────────────────────────────────────────────────────

@dataclass
class SFTExample:
    """One tokenized conversation with assistant-only loss targets."""
    input_ids: list[int]      # length L
    target_ids: list[int]     # length L; IGNORE_INDEX (-100) on non-assistant tokens


@dataclass
class SFTConfig:
    epochs: int = 3
    batch_size: int = 8
    grad_accum_steps: int = 1
    learning_rate: float = 1e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    max_seq_len: int = 1024
    pack_sequences: bool = True
    eot_loss_weight: float = 3.0   # Upweight <|eot|> so assistant turns stop cleanly
    grad_checkpoint: bool = False
    precision: str = "auto"
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def pack_sft_examples(
    examples: list[SFTExample], max_seq_len: int, *, separator_id: int | None = None
) -> list[SFTExample]:
    """Pack short conversations back-to-back up to ``max_seq_len`` to eliminate padding waste.

    Preserves the closing ``<|eot|>`` target at the end of every conversation
    (so the model learns to stop cleanly) while inserting a masked separator
    step between conversations so conversation A never predicts conversation B.
    """
    packed: list[SFTExample] = []
    cur_in: list[int] = []
    cur_tg: list[int] = []

    for ex in examples:
        inp = ex.input_ids[:max_seq_len]
        tgt = ex.target_ids[:max_seq_len]
        if not inp:
            continue
        sep_cost = 1 if cur_in else 0
        if cur_in and len(cur_in) + sep_cost + len(inp) > max_seq_len:
            packed.append(SFTExample(cur_in, cur_tg))
            cur_in = []
            cur_tg = []
        if cur_in:
            # Feed the closing <|eot|> token as input with IGNORE_INDEX target so
            # the prior token's <|eot|> target stays unmasked, while <|eot|> itself
            # does not try to predict the next conversation's header.
            sep = separator_id if separator_id is not None else (
                cur_tg[-1] if cur_tg[-1] != IGNORE_INDEX else 0
            )
            cur_in.append(sep)
            cur_tg.append(IGNORE_INDEX)
        cur_in.extend(inp)
        cur_tg.extend(tgt)
    if cur_in:
        packed.append(SFTExample(cur_in, cur_tg))
    return packed


def _collate_sft(
    examples: list[SFTExample], pad_id: int, max_seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    clipped = [
        (ex.input_ids[:max_seq_len], ex.target_ids[:max_seq_len])
        for ex in examples
        if ex.input_ids
    ]
    max_len = max(len(inp) for inp, _ in clipped)
    B = len(clipped)
    x = torch.full((B, max_len), pad_id, dtype=torch.long)
    y = torch.full((B, max_len), IGNORE_INDEX, dtype=torch.long)
    for i, (inp, tgt) in enumerate(clipped):
        n = len(inp)
        x[i, :n] = torch.tensor(inp, dtype=torch.long)
        y[i, :n] = torch.tensor(tgt, dtype=torch.long)
    return x, y


class SFTTrainer:
    """Assistant-masked Supervised Fine-Tuning trainer for ``AionLM``."""

    def __init__(
        self,
        model: AionLM,
        train_examples: list[SFTExample],
        val_examples: list[SFTExample] | None = None,
        *,
        pad_id: int = 0,
        eot_id: int | None = None,
        config: SFTConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        if not train_examples:
            raise ValueError("SFTTrainer requires at least one training example")
        self.cfg = config or SFTConfig()
        auto_dev, self.amp_dtype = select_device_and_dtype(self.cfg.precision)
        self.device = device or auto_dev
        self.model = model.to(self.device)
        self.model.grad_checkpoint = bool(self.cfg.grad_checkpoint)
        self.max_len = min(self.cfg.max_seq_len, self.model.cfg.max_seq_len)
        self.train_examples = (
            pack_sft_examples(train_examples, self.max_len, separator_id=eot_id)
            if self.cfg.pack_sequences
            else train_examples
        )
        self.val_examples = (
            pack_sft_examples(val_examples, self.max_len, separator_id=eot_id)
            if (val_examples and self.cfg.pack_sequences)
            else (val_examples or [])
        )
        self.pad_id = pad_id
        self.eot_id = eot_id

        self.optimizer = build_adamw(
            self.model,
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )
        self.use_scaler = self.device.type == "cuda" and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

    def _autocast(self):
        if self.device.type == "cuda" and self.amp_dtype in (torch.bfloat16, torch.float16):
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    @torch.inference_mode()
    def evaluate(self) -> float | None:
        if not self.val_examples:
            return None
        self.model.eval()
        losses = []
        bs = self.cfg.batch_size
        for i in range(0, len(self.val_examples), bs):
            batch = self.val_examples[i : i + bs]
            x, y = _collate_sft(batch, self.pad_id, self.max_len)
            x, y = x.to(self.device), y.to(self.device)
            with self._autocast():
                _, loss = self.model(x, targets=y, ignore_index=IGNORE_INDEX)
            if not torch.isnan(loss):
                losses.append(float(loss.item()))
        self.model.train()
        return float(np.mean(losses)) if losses else None

    def train(self, *, progress_fn=None) -> dict:
        rng = np.random.default_rng(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        self.model.train()

        n = len(self.train_examples)
        bs = self.cfg.batch_size
        steps_per_epoch = max(1, math.ceil(n / bs))
        total_opt_steps = max(1, math.ceil((steps_per_epoch * self.cfg.epochs) / self.cfg.grad_accum_steps))

        t0 = time.monotonic()
        opt_step = 0
        micro_count = 0
        loss_history: list[float] = []
        val_loss_history: list[float] = []
        trained_tokens = 0

        self.optimizer.zero_grad(set_to_none=True)

        for epoch in range(self.cfg.epochs):
            order = rng.permutation(n)
            epoch_losses: list[float] = []

            for start in range(0, n, bs):
                idxs = order[start : start + bs]
                batch = [self.train_examples[int(k)] for k in idxs]
                x, y = _collate_sft(batch, self.pad_id, self.max_len)
                valid_toks = int((y != IGNORE_INDEX).sum().item())
                if valid_toks == 0:
                    continue
                trained_tokens += valid_toks
                x, y = x.to(self.device), y.to(self.device)

                with self._autocast():
                    if self.eot_id is not None and self.cfg.eot_loss_weight != 1.0:
                        logits, _ = self.model(x)
                        per_tok = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            y.reshape(-1),
                            ignore_index=IGNORE_INDEX,
                            reduction="none",
                        )
                        flat_y = y.reshape(-1)
                        valid = flat_y != IGNORE_INDEX
                        weights = torch.where(
                            flat_y == self.eot_id,
                            torch.full_like(per_tok, float(self.cfg.eot_loss_weight)),
                            torch.ones_like(per_tok),
                        ) * valid.float()
                        loss = (per_tok * weights).sum() / weights.sum().clamp(min=1.0)
                    else:
                        _, loss = self.model(x, targets=y, ignore_index=IGNORE_INDEX)
                    scaled = loss / self.cfg.grad_accum_steps
                if self.use_scaler:
                    self.scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                epoch_losses.append(float(loss.item()))
                micro_count += 1

                if micro_count % self.cfg.grad_accum_steps == 0 or (start + bs >= n):
                    progress = opt_step / max(1, total_opt_steps)
                    lr = self.cfg.min_lr + 0.5 * (self.cfg.learning_rate - self.cfg.min_lr) * (
                        1.0 + math.cos(math.pi * min(1.0, progress))
                    )
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = lr
                    if self.use_scaler:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    if self.use_scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

            mean_ep = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            loss_history.append(mean_ep)
            val_loss = self.evaluate()
            if val_loss is not None:
                val_loss_history.append(val_loss)
            if progress_fn:
                msg = f"sft epoch {epoch + 1}/{self.cfg.epochs} loss={mean_ep:.4f}"
                if val_loss is not None:
                    msg += f" val={val_loss:.4f}"
                progress_fn((epoch + 1) / self.cfg.epochs, msg)

        elapsed = time.monotonic() - t0
        return {
            "stage": "sft",
            "epochs": self.cfg.epochs,
            "examples": n,
            "trained_assistant_tokens": trained_tokens,
            "initial_loss": round(loss_history[0], 6) if loss_history else 0.0,
            "final_loss": round(loss_history[-1], 6) if loss_history else 0.0,
            "final_val_loss": round(val_loss_history[-1], 6) if val_loss_history else None,
            "loss_history": [round(v, 5) for v in loss_history],
            "val_loss_history": [round(v, 5) for v in val_loss_history],
            "training_time_s": round(elapsed, 3),
            "param_count": self.model.param_count(),
        }


# ── DPO ───────────────────────────────────────────────────────────────────────

@dataclass
class DPOPair:
    """One preference training pair (prompt + chosen reply vs. rejected reply)."""
    chosen_input_ids: list[int]
    chosen_target_ids: list[int]     # IGNORE_INDEX on prompt tokens
    rejected_input_ids: list[int]
    rejected_target_ids: list[int]   # IGNORE_INDEX on prompt tokens


@dataclass
class DPOConfig:
    epochs: int = 2
    batch_size: int = 4
    learning_rate: float = 2e-5
    beta: float = 0.1
    nll_weight: float = 0.2       # RPO-style chosen-token NLL anchor to prevent mode collapse
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    max_seq_len: int = 1024
    precision: str = "auto"
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _sequence_logps(
    model: AionLM,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(sum_logps, mean_nll)`` over non-masked (assistant) tokens."""
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = target_ids != IGNORE_INDEX
    safe_targets = target_ids.clamp(min=0)
    token_lp = log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    masked_lp = token_lp * mask
    seq_sum = masked_lp.sum(dim=-1)
    token_count = mask.sum().clamp(min=1)
    mean_nll = -masked_lp.sum() / token_count
    return seq_sum, mean_nll


class DPOTrainer:
    """Direct Preference Optimization trainer for ``AionLM``."""

    def __init__(
        self,
        model: AionLM,
        pairs: list[DPOPair],
        *,
        pad_id: int = 0,
        config: DPOConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        if not pairs:
            raise ValueError("DPOTrainer requires at least one preference pair")
        self.cfg = config or DPOConfig()
        auto_dev, self.amp_dtype = select_device_and_dtype(self.cfg.precision)
        self.device = device or auto_dev
        self.model = model.to(self.device)
        # Frozen reference snapshot of the pre-DPO policy
        self.ref_model = copy.deepcopy(self.model).to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.pairs = pairs
        self.pad_id = pad_id
        self.max_len = min(self.cfg.max_seq_len, self.model.cfg.max_seq_len)
        self.optimizer = build_adamw(
            self.model,
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )

    def train(self, *, progress_fn=None) -> dict:
        rng = np.random.default_rng(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        self.model.train()

        n = len(self.pairs)
        bs = self.cfg.batch_size
        t0 = time.monotonic()
        loss_history: list[float] = []
        acc_history: list[float] = []
        margin_history: list[float] = []

        for epoch in range(self.cfg.epochs):
            order = rng.permutation(n)
            ep_losses, ep_accs, ep_margins = [], [], []

            for start in range(0, n, bs):
                batch = [self.pairs[int(k)] for k in order[start : start + bs]]
                cx, cy = _collate_sft(
                    [SFTExample(p.chosen_input_ids, p.chosen_target_ids) for p in batch],
                    self.pad_id, self.max_len,
                )
                rx, ry = _collate_sft(
                    [SFTExample(p.rejected_input_ids, p.rejected_target_ids) for p in batch],
                    self.pad_id, self.max_len,
                )
                cx, cy = cx.to(self.device), cy.to(self.device)
                rx, ry = rx.to(self.device), ry.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                pi_chosen, chosen_nll = _sequence_logps(self.model, cx, cy)
                pi_rejected, _ = _sequence_logps(self.model, rx, ry)
                with torch.no_grad():
                    ref_chosen, _ = _sequence_logps(self.ref_model, cx, cy)
                    ref_rejected, _ = _sequence_logps(self.ref_model, rx, ry)

                chosen_rewards = self.cfg.beta * (pi_chosen - ref_chosen)
                rejected_rewards = self.cfg.beta * (pi_rejected - ref_rejected)
                margins = chosen_rewards - rejected_rewards
                dpo_loss = -F.logsigmoid(margins).mean()
                loss = dpo_loss + self.cfg.nll_weight * chosen_nll
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

                ep_losses.append(float(loss.item()))
                ep_accs.append(float((margins > 0).float().mean().item()))
                ep_margins.append(float(margins.mean().item()))

            mean_loss = float(np.mean(ep_losses))
            mean_acc = float(np.mean(ep_accs))
            mean_margin = float(np.mean(ep_margins))
            loss_history.append(mean_loss)
            acc_history.append(mean_acc)
            margin_history.append(mean_margin)
            if progress_fn:
                progress_fn(
                    (epoch + 1) / self.cfg.epochs,
                    f"dpo epoch {epoch + 1}/{self.cfg.epochs} loss={mean_loss:.4f} acc={mean_acc:.2%} margin={mean_margin:+.3f}",
                )

        elapsed = time.monotonic() - t0
        return {
            "stage": "dpo",
            "epochs": self.cfg.epochs,
            "pairs": n,
            "beta": self.cfg.beta,
            "initial_loss": round(loss_history[0], 6) if loss_history else 0.0,
            "final_loss": round(loss_history[-1], 6) if loss_history else 0.0,
            "final_preference_accuracy": round(acc_history[-1], 4) if acc_history else 0.0,
            "final_reward_margin": round(margin_history[-1], 4) if margin_history else 0.0,
            "loss_history": [round(v, 5) for v in loss_history],
            "training_time_s": round(elapsed, 3),
            "param_count": self.model.param_count(),
        }


# ── GRPO utility ──────────────────────────────────────────────────────────────

def compute_grpo_advantages(rewards: list[float] | np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Group-relative advantage normalization for verifiable-reward RL (GRPO)."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return r
    return (r - r.mean()) / (r.std() + eps)
