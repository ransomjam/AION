"""Generator — the main inference engine for decoder-only language models.

The generation loop is implemented once here.  Sampling strategy, logits
processing, and stopping conditions are all injected — the loop never
branches on strategy type.

Pipeline per step
-----------------
1. Forward pass: context → logits [1, seq, vocab]
2. Extract last-position logits: logits[0, -1, :]
3. LogitsProcessorList: temperature → top-k → top-p → repetition penalty
4. Sampler: greedy argmax or multinomial draw
5. Record TokenStep
6. Call StreamingCallback.on_token
7. Check StoppingCriteriaList → break if any fires
8. Append token to context; apply sliding window if needed

Context management
------------------
The context is a plain np.ndarray [1, current_len] grown by one token per
step.  When it reaches max_context_len, the oldest tokens are dropped from
the left (sliding window).  This is the correct extension point for KV cache:
replace the slice with incremental key/value reuse without changing the
generate() interface.

Sampler construction
--------------------
Generator builds the processor list and sampler from GenerationConfig
internally.  For testing or advanced use, processors and sampler can be
injected directly via the constructor.
"""

from __future__ import annotations

import inspect
import math
import time

import numpy as np

from aion import backend
from aion.attention.attention import KVCache
from aion.nn.tensor import no_grad

from .config import GenerationConfig
from .processors import (
    LogitsProcessorList,
    MinNewTokensProcessor,
    NoRepeatNGramProcessor,
    RepetitionPenaltyProcessor,
    TemperatureProcessor,
    TopKProcessor,
    TopPProcessor,
)
from .result import GenerationMetrics, GenerationResult, TokenStep
from .sampler import GreedySampler, Sampler, StochasticSampler
from .stopping import (
    EosTokenCriteria,
    MaxNewTokensCriteria,
    StopSequenceCriteria,
    StopTokenIdsCriteria,
    StoppingCriteriaList,
)
from .streaming import StreamingCallback


def _entropy(probs: np.ndarray) -> float:
    eps = 1e-9
    return float(-np.sum(probs * np.log(probs + eps)))


def _raw_distribution_stats(logits_np: np.ndarray) -> tuple[float, float]:
    """Compute true pre-temperature Shannon entropy (nats) and top-1 probability."""
    shifted = logits_np - float(np.max(logits_np))
    exps = np.exp(np.clip(shifted, -80.0, 0.0))
    total = float(np.sum(exps))
    if total <= 0.0 or not math.isfinite(total):
        return 0.0, 0.0
    raw_probs = exps / total
    return _entropy(raw_probs), float(np.max(raw_probs))


def _build_processors(cfg: GenerationConfig, eos_id: int | None = None) -> LogitsProcessorList:
    """Construct the logits processor pipeline from a GenerationConfig.

    Ordering:
        min_new_tokens -> repetition_penalty -> no_repeat_ngram
        -> temperature -> top_k -> top_p
    Running repetition and n-gram blocking *before* temperature/top-k/top-p
    ensures alternative tokens are not pruned away before repeated tokens are
    demoted.
    """
    pl = LogitsProcessorList()
    if cfg.min_new_tokens > 0:
        stop_ids = list(cfg.stop_token_ids or [])
        if cfg.stop_on_eos and eos_id is not None and eos_id not in stop_ids:
            stop_ids.append(eos_id)
        if stop_ids:
            pl.append(MinNewTokensProcessor(cfg.min_new_tokens, stop_ids))
    if cfg.repetition_penalty != 1.0:
        pl.append(RepetitionPenaltyProcessor(cfg.repetition_penalty))
    if cfg.no_repeat_ngram_size > 1:
        pl.append(NoRepeatNGramProcessor(cfg.no_repeat_ngram_size))
    if cfg.strategy != "greedy" and cfg.temperature != 1.0:
        pl.append(TemperatureProcessor(cfg.temperature))
    if cfg.top_k > 0:
        pl.append(TopKProcessor(cfg.top_k))
    if cfg.top_p < 1.0:
        pl.append(TopPProcessor(cfg.top_p))
    return pl


def _build_sampler(cfg: GenerationConfig, rng: np.random.Generator) -> Sampler:
    """Construct the sampler from a GenerationConfig."""
    if cfg.strategy == "greedy":
        return GreedySampler()
    return StochasticSampler(rng=rng)


def _build_stopping(cfg: GenerationConfig, eos_id: int | None) -> StoppingCriteriaList:
    """Construct the stopping criteria list from a GenerationConfig."""
    sl = StoppingCriteriaList()
    sl.append(MaxNewTokensCriteria(cfg.max_new_tokens))
    if cfg.stop_on_eos and eos_id is not None:
        sl.append(EosTokenCriteria(eos_id))
    if cfg.stop_token_ids:
        sl.append(StopTokenIdsCriteria(cfg.stop_token_ids))
    if cfg.stop_sequences:
        sl.append(StopSequenceCriteria(cfg.stop_sequences))
    return sl


def _supports_kv_cache(model) -> bool:
    """Return True if ``model.forward`` accepts a ``kv_cache`` keyword argument."""
    fwd = getattr(model, "forward", None)
    if fwd is None:
        return False
    try:
        sig = inspect.signature(fwd)
        return "kv_cache" in sig.parameters
    except (TypeError, ValueError):
        return False


class Generator:
    """Inference engine for a ``GPTModel``.

    Parameters
    ----------
    model:
        A trained ``GPTModel`` instance.  Set to eval mode before generating.
    tokenizer:
        A ``Tokenizer`` instance used to encode prompts and decode tokens.
    eos_token_id:
        Token id for end-of-sequence.  Used by ``EosTokenCriteria`` when
        ``GenerationConfig.stop_on_eos=True``.  If None, EOS stopping is
        disabled regardless of config.
    rng:
        NumPy random generator for stochastic sampling.
    processors:
        Optional pre-built ``LogitsProcessorList``.  If provided, overrides
        the processor pipeline built from ``GenerationConfig``.
    sampler:
        Optional pre-built ``Sampler``.  If provided, overrides the sampler
        built from ``GenerationConfig``.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        processors: LogitsProcessorList | None = None,
        sampler: Sampler | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self._rng = rng or np.random.default_rng()
        self._processors = processors   # None → built per call from config
        self._sampler = sampler         # None → built per call from config

    def generate(
        self,
        prompt: str | np.ndarray,
        config: GenerationConfig | None = None,
        *,
        callback: StreamingCallback | None = None,
    ) -> GenerationResult:
        """Run the generation loop and return a ``GenerationResult``.

        Parameters
        ----------
        prompt:
            Either a string (encoded via the tokenizer) or a pre-encoded
            integer array of shape ``[seq]`` or ``[1, seq]``.
        config:
            ``GenerationConfig`` controlling all generation behaviour.
            Defaults to ``GenerationConfig()`` (greedy, 128 tokens).
        callback:
            Optional ``StreamingCallback`` called after each token.
        """
        if config is None:
            config = GenerationConfig()
        config.validate()

        # ── encode prompt ─────────────────────────────────────────────────────
        if isinstance(prompt, str):
            prompt_str = prompt
            prompt_ids = self.tokenizer.encode(prompt)
        else:
            prompt_str = ""
            arr = np.asarray(prompt, dtype=np.int32)
            prompt_ids = arr.flatten().tolist()

        # ── build pipeline (use injected or build from config) ────────────────
        processors = self._processors if self._processors is not None \
            else _build_processors(config, self.eos_token_id)
        sampler = self._sampler if self._sampler is not None \
            else _build_sampler(config, self._rng)
        stopping = _build_stopping(config, self.eos_token_id)

        # ── context window: truncate prompt if needed ─────────────────────────
        budget = config.max_context_len - config.max_new_tokens
        if budget > 0 and len(prompt_ids) > budget:
            prompt_ids = prompt_ids[-budget:]   # keep most recent tokens

        context = np.array(prompt_ids, dtype=np.int32)[np.newaxis, :]  # [1, seq]
        prompt_token_count = len(prompt_ids)

        # ── generation loop ───────────────────────────────────────────────────
        self.model.eval()
        generated_ids: list[int] = []
        steps: list[TokenStep] = []
        stopped_by = "max_new_tokens"
        t_start = time.monotonic()

        model_max_seq = getattr(getattr(self.model, "cfg", None), "max_seq_len", config.max_context_len)
        effective_max_ctx = min(config.max_context_len, model_max_seq)
        use_cache = config.use_kv_cache and _supports_kv_cache(self.model)
        kv_cache = KVCache() if use_cache else None
        next_input = context

        with no_grad():
            for step_idx in range(config.max_new_tokens):
                if callback is not None and callback.should_stop():
                    stopped_by = "cancelled"
                    break

                t_step = time.monotonic()

                # Forward pass — no gradient graph constructed
                if kv_cache is not None:
                    logits_tensor, _ = self.model(next_input, kv_cache=kv_cache)
                else:
                    logits_tensor, _ = self.model(context)
                logits_np = np.asarray(backend.to_host(logits_tensor.data[0, -1, :]), dtype=np.float64).copy()
                raw_ent, raw_t1 = _raw_distribution_stats(logits_np)

                # Logits processing
                logits_np = processors(logits_np, generated_ids)

                # Sampling
                token_id, probs = sampler.sample(logits_np)

                # Decode token
                try:
                    token_str = self.tokenizer.decode([token_id])
                except Exception:
                    token_str = f"<{token_id}>"

                # Top-N candidates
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

                # Streaming callback
                if callback is not None:
                    callback.on_token(token_id, token_str, step_record)

                # Decode generated so far for stop-sequence checking
                try:
                    decoded_so_far = self.tokenizer.decode(generated_ids)
                except Exception:
                    decoded_so_far = ""

                # Stopping criteria
                if stopping(generated_ids, token_id, decoded_so_far):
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

                # Append to context and apply sliding window if needed
                next_tok_arr = np.array([[token_id]], dtype=np.int32)
                context = np.concatenate([context, next_tok_arr], axis=1)
                if context.shape[1] > effective_max_ctx:
                    context = context[:, -effective_max_ctx:]
                    # Sliding window shifts positions; disable KV cache for remainder
                    kv_cache = None
                    stopped_by = "max_context"
                else:
                    next_input = next_tok_arr

        # ── assemble result ───────────────────────────────────────────────────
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
