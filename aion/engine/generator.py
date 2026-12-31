"""AionGenerator — KV-cached streaming inference engine for ``AionLM``.

Implements the exact ``Generator.generate()`` contract from ``aion.inference``
so the Inference Lab, Evaluation Lab, and Chat layer treat ``gpt-v1`` and
``aion-lm-v1`` models identically.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from aion.inference.config import GenerationConfig
from aion.inference.generator import (
    _build_processors,
    _build_sampler,
    _build_stopping,
    _entropy,
    _raw_distribution_stats,
)
from aion.inference.result import GenerationMetrics, GenerationResult, TokenStep
from aion.inference.streaming import StreamingCallback

from .model import AionLM, TorchKVCache


class AionGenerator:
    """Fast KV-cached generator for an ``AionLM`` model."""

    def __init__(
        self,
        model: AionLM,
        tokenizer,
        *,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_id", None)
        self._rng = rng or np.random.default_rng()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device

    def generate(
        self,
        prompt: str | np.ndarray | list[int],
        config: GenerationConfig | None = None,
        *,
        callback: StreamingCallback | None = None,
    ) -> GenerationResult:
        if config is None:
            config = GenerationConfig()
        config.validate()

        if isinstance(prompt, str):
            prompt_str = prompt
            prompt_ids = self.tokenizer.encode(prompt)
        else:
            prompt_str = ""
            prompt_ids = [int(x) for x in np.asarray(prompt).flatten().tolist()]

        if not prompt_ids:
            bos = getattr(self.tokenizer, "bos_id", 0)
            prompt_ids = [int(bos)]

        processors = _build_processors(config, self.eos_token_id)
        sampler = _build_sampler(config, self._rng)
        stopping = _build_stopping(config, self.eos_token_id)

        effective_max_ctx = min(config.max_context_len, self.model.cfg.max_seq_len)
        budget = effective_max_ctx - config.max_new_tokens
        if budget > 0 and len(prompt_ids) > budget:
            prompt_ids = prompt_ids[-budget:]
        elif len(prompt_ids) >= effective_max_ctx:
            prompt_ids = prompt_ids[-(effective_max_ctx - 1):]

        prompt_token_count = len(prompt_ids)
        self.model.eval()

        generated_ids: list[int] = []
        steps: list[TokenStep] = []
        stopped_by = "max_new_tokens"
        t_start = time.monotonic()

        use_cache = config.use_kv_cache
        kv_cache = TorchKVCache() if use_cache else None
        context_ids = list(prompt_ids)
        next_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            for step_idx in range(config.max_new_tokens):
                if callback is not None and callback.should_stop():
                    stopped_by = "cancelled"
                    break

                t_step = time.monotonic()
                if kv_cache is not None:
                    logits_t, _ = self.model(next_ids, kv_cache=kv_cache)
                else:
                    ctx_t = torch.tensor([context_ids], dtype=torch.long, device=self.device)
                    logits_t, _ = self.model(ctx_t)

                logits_np = logits_t[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
                raw_ent, raw_t1 = _raw_distribution_stats(logits_np)
                logits_np = processors(logits_np, generated_ids)
                token_id, probs = sampler.sample(logits_np)

                try:
                    token_str = self.tokenizer.decode([token_id])
                except Exception:
                    token_str = f"<{token_id}>"

                top_n = min(config.top_candidates, len(probs))
                top_idx = np.argpartition(probs, -top_n)[-top_n:]
                top_idx = top_idx[np.argsort(probs[top_idx])[::-1]]
                candidates = []
                for tid in top_idx:
                    try:
                        tstr = self.tokenizer.decode([int(tid)])
                    except Exception:
                        tstr = f"<{int(tid)}>"
                    candidates.append({
                        "token_id": int(tid),
                        "token_str": tstr,
                        "prob": round(float(probs[tid]), 8),
                    })

                elapsed_ms = (time.monotonic() - t_step) * 1000.0
                step_record = TokenStep(
                    step=step_idx,
                    token_id=token_id,
                    token_str=token_str,
                    prob=round(float(probs[token_id]), 8),
                    entropy=round(_entropy(probs), 6),
                    top_candidates=candidates,
                    elapsed_ms=round(elapsed_ms, 3),
                    raw_entropy=round(raw_ent, 6),
                    raw_top1_prob=round(raw_t1, 6),
                )
                steps.append(step_record)
                generated_ids.append(token_id)

                # Decode before stopping/callback checks
                try:
                    decoded_so_far = self.tokenizer.decode(generated_ids)
                except Exception:
                    decoded_so_far = ""

                # Check stop criteria before emitting a stop token's empty string
                hit_stop = stopping(generated_ids, token_id, decoded_so_far)

                if callback is not None and not (
                    hit_stop and (
                        (config.stop_on_eos and token_id == self.eos_token_id)
                        or (config.stop_token_ids and token_id in config.stop_token_ids)
                    )
                ):
                    callback.on_token(token_id, token_str, step_record)

                if hit_stop:
                    if config.stop_on_eos and token_id == self.eos_token_id:
                        stopped_by = "eos"
                    elif config.stop_token_ids and token_id in config.stop_token_ids:
                        stopped_by = "stop_token"
                    elif config.stop_sequences and any(
                        decoded_so_far.endswith(s) for s in config.stop_sequences
                    ):
                        stopped_by = "stop_sequence"
                    else:
                        stopped_by = "max_new_tokens"
                    break

                context_ids.append(token_id)
                if len(context_ids) >= effective_max_ctx:
                    context_ids = context_ids[-effective_max_ctx:]
                    kv_cache = None
                    stopped_by = "max_context"
                else:
                    next_ids = torch.tensor([[token_id]], dtype=torch.long, device=self.device)

        generation_time = time.monotonic() - t_start
        n_generated = len(generated_ids)
        try:
            generated_text = self.tokenizer.decode(generated_ids)
        except Exception:
            generated_text = "".join(s.token_str for s in steps)

        mean_entropy = float(np.mean([s.entropy for s in steps])) if steps else 0.0
        mean_top1 = float(np.mean([s.prob for s in steps])) if steps else 0.0
        raw_ents = [s.raw_entropy for s in steps if s.raw_entropy is not None]
        raw_t1s = [s.raw_top1_prob for s in steps if s.raw_top1_prob is not None]
        mean_raw_entropy = round(float(np.mean(raw_ents)), 6) if raw_ents else None
        mean_raw_top1 = round(float(np.mean(raw_t1s)), 6) if raw_t1s else None
        tps = n_generated / generation_time if generation_time > 0 else 0.0

        metrics = GenerationMetrics(
            prompt_tokens=prompt_token_count,
            generated_tokens=n_generated,
            total_tokens=prompt_token_count + n_generated,
            generation_time_s=round(generation_time, 4),
            tokens_per_sec=round(tps, 2),
            mean_entropy=round(mean_entropy, 6),
            mean_top1_prob=round(mean_top1, 6),
            stopped_by=stopped_by,
            mean_raw_entropy=mean_raw_entropy,
            mean_raw_top1_prob=mean_raw_top1,
        )

        result = GenerationResult(
            prompt=prompt_str,
            generated_text=generated_text,
            full_text=prompt_str + generated_text,
            generated_ids=generated_ids,
            steps=steps,
            metrics=metrics,
            config=config.to_dict(),
        )
        if callback is not None:
            callback.on_complete(result)
        return result
