"""Unified model runtime, streaming chat orchestrator, and evaluator for AION app.

Bridges both model architectures stored inside a project's ``models/`` folder:
- ``aion-lm-v1`` (modern RoPE / GQA / SwiGLU sovereign engine in ``aion.engine``)
- ``gpt-v1``     (pure NumPy/CuPy GPT in ``aion.gpt``)

Keeps a small thread-safe in-memory cache of loaded models so multi-turn chat
streams immediately without reloading weights on every message.
"""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np

from aion.chat import (
    CalibrationConfig,
    CalibrationDecision,
    ChatTemplate,
    ConversationStore,
    DEFAULT_SYSTEM_PROMPT,
    DiscussionRecorder,
    ProjectRetriever,
    SovereignKnowledgeBase,
    ToolRegistry,
    build_self_awareness_decision,
    detect_language,
    evaluate_probe,
    has_repetition_collapse,
    is_realtime_offline_query,
    select_clean_context,
    trim_to_clean_sentence,
)
from aion.datasets.store import DatasetStore
from aion.engine import AionGenerator, AionModelNotFound, AionModelStore, ARCHITECTURE as AION_LM_ARCH
from aion.gpt.store import ARCHITECTURE as GPT_ARCH, GPTNotFound, GPTStore
from aion.inference.config import GenerationConfig
from aion.inference.generator import Generator as NativeGenerator
from aion.inference.streaming import StreamingCallback
from aion.tokenizers.store import TokenizerNotFound, TokenizerStore
from aion.util import now_iso

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: OrderedDict[tuple[str, str, str], tuple[object, object, dict, str]] = OrderedDict()
_MAX_CACHED_MODELS = 3

_CANCEL_LOCK = threading.Lock()
_ACTIVE_CANCELS: dict[str, threading.Event] = {}


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def register_cancel_token(request_id: str) -> threading.Event:
    ev = threading.Event()
    with _CANCEL_LOCK:
        _ACTIVE_CANCELS[request_id] = ev
    return ev


def release_cancel_token(request_id: str) -> None:
    with _CANCEL_LOCK:
        _ACTIVE_CANCELS.pop(request_id, None)


def request_cancel(request_id: str) -> bool:
    with _CANCEL_LOCK:
        ev = _ACTIVE_CANCELS.get(request_id)
    if ev is not None:
        ev.set()
        return True
    return False


# ── Unified model discovery & loading ─────────────────────────────────────────

def list_project_models(project) -> list[dict]:
    """List all ``aion-lm-v1`` and ``gpt-v1`` models in ``project``."""
    models_dir = project.dir("models")
    aion_models = AionModelStore(models_dir).list()
    gpt_models = GPTStore(models_dir).list()
    combined = aion_models + gpt_models
    combined.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    return combined


def open_model_manifest(project, model_id: str) -> dict:
    models_dir = project.dir("models")
    aion_store = AionModelStore(models_dir)
    if aion_store.exists(model_id):
        return aion_store.open_manifest(model_id)
    gpt_store = GPTStore(models_dir)
    if gpt_store.exists(model_id):
        return gpt_store.open_manifest(model_id)
    raise AionModelNotFound(f"no model {model_id!r} in project {project.id!r}")


def delete_project_model(project, model_id: str) -> None:
    models_dir = project.dir("models")
    aion_store = AionModelStore(models_dir)
    if aion_store.exists(model_id):
        aion_store.delete(model_id)
        clear_model_cache()
        return
    gpt_store = GPTStore(models_dir)
    if gpt_store.exists(model_id):
        gpt_store.delete(model_id)
        clear_model_cache()
        return
    raise AionModelNotFound(f"no model {model_id!r} in project {project.id!r}")


def _resolve_tokenizer(project, manifest: dict):
    ts = TokenizerStore(project.dir("tokenizers"))
    tok_id = manifest.get("tokenizer_id") or project.manifest.get("defaults", {}).get("tokenizer")
    if tok_id and ts.exists(tok_id):
        return ts.load(tok_id)
    toks = ts.list()
    if toks:
        return ts.load(toks[0]["id"])
    raise TokenizerNotFound("no tokenizer found in project for this model")


def load_model_bundle(project, model_id: str) -> tuple[object, object, dict, str]:
    """Load ``(model, tokenizer, manifest, architecture)`` with LRU caching."""
    manifest = open_model_manifest(project, model_id)
    arch = manifest.get("architecture", AION_LM_ARCH)
    fp = manifest.get("model_fingerprint", "")
    key = (str(project.root), model_id, fp)

    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(key)
            return _MODEL_CACHE[key]

    tokenizer = _resolve_tokenizer(project, manifest)
    models_dir = project.dir("models")
    if arch == AION_LM_ARCH:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = AionModelStore(models_dir).load(model_id, device=dev)
    elif arch == GPT_ARCH:
        model = GPTStore(models_dir).load(model_id)
    else:
        raise ValueError(f"unsupported model architecture {arch!r}")

    bundle = (model, tokenizer, manifest, arch)
    with _CACHE_LOCK:
        _MODEL_CACHE[key] = bundle
        while len(_MODEL_CACHE) > _MAX_CACHED_MODELS:
            _MODEL_CACHE.popitem(last=False)
    return bundle


def build_generator(model, tokenizer, arch: str, *, seed: int | None = None):
    rng = np.random.default_rng(seed)
    eos_id = getattr(tokenizer, "eos_id", None)
    if arch == AION_LM_ARCH:
        return AionGenerator(model, tokenizer, eos_token_id=eos_id, rng=rng)
    return NativeGenerator(model, tokenizer, eos_token_id=eos_id, rng=rng)


# ── Streaming chat execution ──────────────────────────────────────────────────

class _EventStreamCallback(StreamingCallback):
    """Forwards token steps to an emitter callback and checks cancellation."""

    def __init__(
        self,
        emit: Callable[[str, dict], None],
        cancel_event: threading.Event,
    ) -> None:
        self._emit = emit
        self._cancel = cancel_event

    def on_token(self, token_id: int, token_str: str, step) -> None:
        if token_str:
            self._emit("token", {
                "token": token_str,
                "token_id": token_id,
                "step": step.step,
                "prob": step.prob,
                "elapsed_ms": step.elapsed_ms,
            })

    def should_stop(self) -> bool:
        return self._cancel.is_set()


def run_chat_turn(
    project,
    *,
    session_id: str,
    model_id: str,
    user_message: str,
    emit: Callable[[str, dict], None] | None = None,
    cancel_event: threading.Event | None = None,
    temperature: float = 0.5,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
    max_new_tokens: int = 256,
    strategy: str | None = None,
    system_prompt: str | None = None,
    use_rag: bool = False,
    use_tools: bool = False,
    enable_thinking: bool = False,
    seed: int | None = None,
    request_id: str | None = None,
    source: str = "local",
    client_hash: str = "local",
    host: str = "",
) -> dict:
    """Execute one interactive multi-turn chat round with optional streaming, RAG, and tools."""
    emit = emit or (lambda _ev, _data: None)
    cancel_ev = cancel_event or threading.Event()
    req_id = request_id or uuid.uuid4().hex[:10]

    conv_store = ConversationStore(project.dir("conversations"))
    session = conv_store.get(session_id)
    if system_prompt is not None and system_prompt != session.get("system_prompt"):
        session = conv_store.update(session_id, system_prompt=system_prompt)
    if model_id and model_id != session.get("model_id"):
        session = conv_store.update(session_id, model_id=model_id)

    model, tokenizer, manifest, arch = load_model_bundle(project, model_id)
    generator = build_generator(model, tokenizer, arch, seed=seed)

    # Persist user message immediately
    session = conv_store.append_message(
        session_id, {"role": "user", "content": user_message}
    )

    emit("start", {
        "request_id": req_id,
        "session_id": session_id,
        "model_id": model_id,
        "model_name": manifest.get("name", model_id),
        "architecture": arch,
    })

    # Optional Project RAG grounding
    citations: list[dict] = []
    rag_context = ""
    retriever = ProjectRetriever(project.data_dir())
    if use_rag:
        citations = retriever.search(user_message, top_k=3, include_sovereign_kb=True)
        if citations:
            rag_context = ProjectRetriever.format_context(citations)
            emit("citations", {"citations": citations})

    # Optional local tool spec
    tools_spec = ""
    tool_registry = ToolRegistry(retriever=retriever) if use_tools else None
    if tool_registry is not None:
        tools_spec = tool_registry.system_spec()

    eff_strategy = strategy or ("greedy" if temperature <= 0.01 else "top_p")
    max_ctx = int(manifest.get("config", {}).get("max_seq_len", 512))
    stop_ids = ChatTemplate.stop_token_ids(tokenizer)
    gen_cfg = GenerationConfig(
        strategy=eff_strategy,
        temperature=max(0.05, float(temperature)),
        top_k=int(top_k) if eff_strategy != "greedy" else 0,
        top_p=float(top_p) if eff_strategy != "greedy" else 1.0,
        repetition_penalty=float(repetition_penalty),
        no_repeat_ngram_size=4,
        min_new_tokens=1,
        max_new_tokens=max(1, min(int(max_new_tokens), max(16, max_ctx - 8))),
        max_context_len=max_ctx,
        stop_sequences=ChatTemplate.stop_sequences(),
        stop_token_ids=stop_ids,
        stop_on_eos=True,
        use_kv_cache=True,
    )

    # Render recent conversation history inside context budget
    history = session["messages"]
    prompt = ChatTemplate.render_prompt(
        history,
        system_prompt=session.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        rag_context=rag_context,
        tools_spec=tools_spec,
    )

    cb = _EventStreamCallback(emit, cancel_ev)
    result = generator.generate(prompt, gen_cfg, callback=cb)

    # Decode with special tokens intact so <|think|> / <|tool|> markers parse cleanly
    raw_with_specials = (
        tokenizer.decode(result.generated_ids, skip_special_tokens=False)
        if hasattr(tokenizer, "decode")
        else result.generated_text
    )
    parsed = ChatTemplate.parse_assistant_output(
        raw_with_specials, started_in_think=enable_thinking
    )

    # Optional single tool-use round if the model emitted a valid <|tool|> call
    executed_tools: list[dict] = []
    if tool_registry is not None and parsed["tool_calls"] and not cancel_ev.is_set():
        for call in parsed["tool_calls"][:2]:
            name = call.get("name")
            if not name:
                continue
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            tool_out = tool_registry.execute(name, args)
            executed_tools.append({"name": name, "arguments": args, "result": tool_out})
            emit("tool_result", {"name": name, "arguments": args, "result": tool_out})
            conv_store.append_message(
                session_id,
                {"role": "tool", "tool_name": name, "content": json.dumps(tool_out, ensure_ascii=False)},
            )
        if executed_tools:
            session = conv_store.get(session_id)
            followup_prompt = ChatTemplate.render_prompt(
                session["messages"],
                system_prompt=session.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
                add_generation_prompt=True,
                enable_thinking=False,
                rag_context=rag_context,
                tools_spec=tools_spec,
            )
            result = generator.generate(followup_prompt, gen_cfg, callback=cb)
            raw_with_specials = tokenizer.decode(result.generated_ids, skip_special_tokens=False)
            parsed = ChatTemplate.parse_assistant_output(raw_with_specials)

    assistant_msg = {
        "role": "assistant",
        "content": parsed["content"] or result.generated_text.strip(),
        "thinking": parsed["thinking"],
        "tool_calls": executed_tools or parsed["tool_calls"],
        "citations": citations,
        "feedback": None,
        "ideal_reply": None,
        "metrics": result.metrics.to_dict(),
        "model_id": model_id,
        "created_at": now_iso(),
    }
    session = conv_store.append_message(session_id, assistant_msg)
    msg_index = len(session["messages"]) - 1

    # Mirror every Research OS chat turn into the unified discussion telemetry log
    record_id = ""
    try:
        rec = DiscussionRecorder(project.dir("telemetry")).record_turn(
            session_id=session_id,
            user_message=user_message,
            assistant_reply=assistant_msg["content"],
            model_id=model_id,
            model_name=manifest.get("name", model_id),
            param_count=int(manifest.get("param_count") or 0),
            surface="research_os",
            source=source,
            client_hash=client_hash,
            host=host,
            turn_index=sum(1 for m in session["messages"] if m.get("role") == "user"),
            abstained=False,
            calibration_reason="research_os",
            raw_entropy=result.metrics.mean_raw_entropy,
            raw_top1_prob=result.metrics.mean_raw_top1_prob,
            citations=citations,
            language=detect_language(user_message),
            metrics=result.metrics.to_dict(),
            request_id=req_id,
        )
        record_id = rec["id"]
    except Exception:
        pass

    payload = {
        "request_id": req_id,
        "record_id": record_id,
        "session": session,
        "message": assistant_msg,
        "message_index": msg_index,
        "metrics": result.metrics.to_dict(),
    }
    emit("done", payload)
    return payload


# ── Public / Investor Showcase Runtime (stateless, read-only, isolated) ──────

def list_public_models(project) -> list[dict]:
    """Return curated public-safe model cards sorted flagship-first."""
    all_models = list_project_models(project)
    # Prefer aligned DPO chat models; fall back to all models if none are DPO.
    dpo_models = [m for m in all_models if m.get("stage") == "dpo"]
    chosen = dpo_models if dpo_models else all_models
    # Sort largest parameter count first so flagship (e.g. 113M) is default #1
    chosen.sort(key=lambda m: (int(m.get("param_count") or 0), m.get("created_at", "")), reverse=True)
    out = []
    for m in chosen:
        cfg = m.get("config") or {}
        out.append({
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "stage": m.get("stage", "chat"),
            "architecture": m.get("architecture", AION_LM_ARCH),
            "param_count": int(m.get("param_count") or 0),
            "context_length": int(cfg.get("max_seq_len") or 512),
            "vocab_size": int(cfg.get("vocab_size") or 0),
            "description": m.get("description", ""),
        })
    return out


class _CalibratedPublicCallback(StreamingCallback):
    """Two-phase streaming callback with neural-uncertainty self-awareness.

    Phase 1 buffers the first ``probe_tokens`` steps while measuring raw
    pre-temperature Shannon entropy & top-1 probability. If the model is
    confident, the buffer flushes immediately and subsequent tokens stream live;
    if uncertain or looping, generation stops early so AION responds with
    honest self-awareness instead of hallucinating.
    """

    def __init__(
        self,
        emit: Callable[[str, dict], None],
        cancel_event: threading.Event,
        *,
        user_text: str,
        vocab_size: int,
        model_name: str,
        param_count: int,
        cal_cfg: CalibrationConfig,
    ) -> None:
        self._emit = emit
        self._cancel = cancel_event
        self._user_text = user_text
        self._vocab_size = vocab_size
        self._model_name = model_name
        self._param_count = param_count
        self._cfg = cal_cfg

        self._buffer: list[tuple[int, str, object]] = []
        self._probe_entropies: list[float] = []
        self._probe_top1s: list[float] = []
        self._window_entropies: list[float] = []
        self._window_top1s: list[float] = []
        self._all_text_parts: list[str] = []

        self.flushed: bool = False
        self.abstained: bool = False
        self.midstream_cut: bool = False
        self.stop_early: bool = False
        self.decision: CalibrationDecision | None = None

    def _emit_step(self, token_id: int, token_str: str, step) -> None:
        if token_str:
            self._emit("token", {
                "token": token_str,
                "token_id": token_id,
                "step": step.step,
                "prob": step.prob,
                "elapsed_ms": step.elapsed_ms,
            })

    def _flush_buffer(self) -> None:
        if self.flushed:
            return
        self.flushed = True
        for tid, tstr, st in self._buffer:
            self._emit_step(tid, tstr, st)
        self._buffer.clear()

    def on_token(self, token_id: int, token_str: str, step) -> None:
        if self.stop_early:
            return
        self._all_text_parts.append(token_str or "")
        r_ent = getattr(step, "raw_entropy", None)
        r_t1 = getattr(step, "raw_top1_prob", None)

        if not self.flushed:
            self._buffer.append((token_id, token_str, step))
            if r_ent is not None:
                self._probe_entropies.append(float(r_ent))
            if r_t1 is not None:
                self._probe_top1s.append(float(r_t1))

            if len(self._buffer) >= self._cfg.probe_tokens:
                probe_text = "".join(self._all_text_parts)
                dec = evaluate_probe(
                    self._user_text,
                    probe_text,
                    raw_entropies=self._probe_entropies,
                    raw_top1s=self._probe_top1s,
                    vocab_size=self._vocab_size,
                    model_name=self._model_name,
                    param_count=self._param_count,
                    config=self._cfg,
                )
                self.decision = dec
                if dec.abstain:
                    self.abstained = True
                    self.stop_early = True
                    return
                self._flush_buffer()
            return

        # Phase 2: already streaming live — emit and monitor for drift / loops
        self._emit_step(token_id, token_str, step)
        if r_ent is not None:
            self._window_entropies.append(float(r_ent))
            if len(self._window_entropies) > self._cfg.midstream_window:
                self._window_entropies.pop(0)
        if r_t1 is not None:
            self._window_top1s.append(float(r_t1))
            if len(self._window_top1s) > self._cfg.midstream_window:
                self._window_top1s.pop(0)

        full_so_far = "".join(self._all_text_parts)
        if has_repetition_collapse(full_so_far):
            self.midstream_cut = True
            self.stop_early = True
            return

        if (
            self._cfg.enabled
            and self._vocab_size >= self._cfg.min_vocab_for_entropy_gate
            and len(self._window_entropies) >= self._cfg.midstream_window
            and len(self._window_top1s) >= self._cfg.midstream_window
        ):
            w_ent = sum(self._window_entropies) / len(self._window_entropies)
            w_t1 = sum(self._window_top1s) / len(self._window_top1s)
            if w_ent >= self._cfg.midstream_max_entropy and w_t1 < self._cfg.midstream_min_top1:
                self.midstream_cut = True
                self.stop_early = True

    def finalize_short_probe(self) -> CalibrationDecision:
        """Evaluate buffered output if generation ended before ``probe_tokens``."""
        if self.decision is not None:
            return self.decision
        probe_text = "".join(self._all_text_parts)
        dec = evaluate_probe(
            self._user_text,
            probe_text,
            raw_entropies=self._probe_entropies,
            raw_top1s=self._probe_top1s,
            vocab_size=self._vocab_size,
            model_name=self._model_name,
            param_count=self._param_count,
            config=self._cfg,
        )
        self.decision = dec
        if dec.abstain:
            self.abstained = True
        else:
            self._flush_buffer()
        return dec

    def should_stop(self) -> bool:
        return self._cancel.is_set() or self.stop_early


def stream_public_chat(
    project,
    *,
    model_id: str | None,
    messages: list[dict],
    emit: Callable[[str, dict], None],
    cancel_event: threading.Event,
    temperature: float = 0.3,
    max_new_tokens: int = 192,
    request_id: str | None = None,
    calibration: CalibrationConfig | None = None,
    session_id: str | None = None,
    source: str = "local",
    client_hash: str = "local",
    host: str = "",
    record_telemetry: bool = True,
) -> dict:
    """Stateless-UI SSE chat generation with epistemic self-awareness and auto-recording."""
    public_models = list_public_models(project)
    if not public_models:
        raise AionModelNotFound("No trained AION models are available yet.")

    allowed_ids = {m["id"] for m in public_models}
    target_id = model_id if (model_id and model_id in allowed_ids) else public_models[0]["id"]

    req_id = request_id or uuid.uuid4().hex[:10]
    pub_sid = (str(session_id).strip()[:64] if session_id else "") or f"pub-{req_id}"
    turn_idx = max(1, sum(1 for m in (messages or []) if isinstance(m, dict) and m.get("role") == "user"))

    model, tokenizer, manifest, arch = load_model_bundle(project, target_id)
    model_name = manifest.get("name", target_id)
    param_count = int(manifest.get("param_count") or 0)
    cfg_dict = manifest.get("config") or {}
    max_ctx = int(cfg_dict.get("max_seq_len", 512))
    vocab_size = int(cfg_dict.get("vocab_size") or getattr(tokenizer, "vocab_size", 0) or 0)
    cal_cfg = calibration if calibration is not None else CalibrationConfig()

    # Smart context isolation prevents abstained/unrelated turns from bleeding across topics
    clean_msgs = select_clean_context(messages or [], param_count=param_count)
    if not clean_msgs or clean_msgs[-1]["role"] != "user":
        raise ValueError("Please enter a message.")
    user_text = clean_msgs[-1]["content"]

    def _log_public_turn(
        *,
        reply: str,
        abstained: bool,
        reason: str,
        raw_entropy: float | None,
        raw_top1: float | None,
        raw_preview: str,
        cits: list[dict],
        lang: str,
        metrics_dict: dict,
    ) -> str:
        if not record_telemetry:
            return ""
        try:
            rec = DiscussionRecorder(project.dir("telemetry")).record_turn(
                session_id=pub_sid,
                user_message=user_text,
                assistant_reply=reply,
                model_id=target_id,
                model_name=model_name,
                param_count=param_count,
                surface="public",
                source=source,
                client_hash=client_hash,
                host=host,
                turn_index=turn_idx,
                abstained=abstained,
                calibration_reason=reason,
                raw_entropy=raw_entropy,
                raw_top1_prob=raw_top1,
                raw_preview=raw_preview,
                citations=cits,
                language=lang,
                metrics=metrics_dict,
                request_id=req_id,
            )
            return rec["id"]
        except Exception:
            return ""

    emit("start", {
        "request_id": req_id,
        "session_id": pub_sid,
        "model_id": target_id,
        "model_name": model_name,
        "param_count": param_count,
        "architecture": arch,
    })

    # Fast offline self-awareness for live/real-time external queries (weather, prices, scores)
    if cal_cfg.enabled and is_realtime_offline_query(user_text):
        dec = build_self_awareness_decision(
            user_text,
            reason="offline_realtime",
            model_name=model_name,
            param_count=param_count,
        )
        rt_metrics = {
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "total_tokens": 0,
            "generation_time_s": 0.0,
            "tokens_per_sec": 0.0,
            "mean_entropy": 0.0,
            "mean_top1_prob": 1.0,
            "stopped_by": "offline_realtime",
        }
        rec_id = _log_public_turn(
            reply=dec.message,
            abstained=True,
            reason=dec.reason,
            raw_entropy=None,
            raw_top1=None,
            raw_preview="",
            cits=[],
            lang=dec.language,
            metrics_dict=rt_metrics,
        )
        emit("token", {"token": dec.message, "token_id": -1, "step": 0, "prob": 1.0, "elapsed_ms": 0.0})
        payload = {
            "request_id": req_id,
            "record_id": rec_id,
            "session_id": pub_sid,
            "model_id": target_id,
            "model_name": model_name,
            "param_count": param_count,
            "content": dec.message,
            "abstained": True,
            "calibration": dec.to_dict(),
            "raw_preview": "",
            "metrics": rt_metrics,
        }
        emit("done", payload)
        return payload

    generator = build_generator(model, tokenizer, arch)
    eff_temp = max(0.05, min(1.2, float(temperature)))
    eff_max_new = max(16, min(int(max_new_tokens), 320, max(16, max_ctx - 16)))
    eff_strategy = "greedy" if eff_temp <= 0.05 else "top_p"

    gen_cfg = GenerationConfig(
        strategy=eff_strategy,
        temperature=eff_temp,
        top_k=40 if eff_strategy != "greedy" else 0,
        top_p=0.9 if eff_strategy != "greedy" else 1.0,
        repetition_penalty=1.18,
        no_repeat_ngram_size=4,
        min_new_tokens=3,
        max_new_tokens=eff_max_new,
        max_context_len=max_ctx,
        stop_sequences=ChatTemplate.stop_sequences(),
        stop_token_ids=ChatTemplate.stop_token_ids(tokenizer),
        stop_on_eos=True,
        use_kv_cache=True,
    )

    # Automatic Sovereign RAG grounding for RAG-trained checkpoints (v2+ / rag_trained)
    rag_grounded = bool(
        (manifest.get("params") or {}).get("rag_trained")
        or "v2" in model_name.lower()
        or "rag" in model_name.lower()
    )
    citations: list[dict] = []
    rag_context = ""
    if rag_grounded:
        kb = SovereignKnowledgeBase()
        citations = kb.search(user_text, top_k=2, min_score=2.0)
        if citations:
            rag_context = SovereignKnowledgeBase.format_context(citations)
            emit("citations", {"citations": citations})

    prompt = ChatTemplate.render_prompt(
        clean_msgs,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        add_generation_prompt=True,
        rag_context=rag_context,
    )
    cb = _CalibratedPublicCallback(
        emit,
        cancel_event,
        user_text=user_text,
        vocab_size=vocab_size,
        model_name=model_name,
        param_count=param_count,
        cal_cfg=cal_cfg,
    )
    result = generator.generate(prompt, gen_cfg, callback=cb)

    # If generation finished before the probe window filled (and wasn't manually cancelled), finalize now
    if not cb.flushed and not cb.abstained and not cancel_event.is_set():
        cb.finalize_short_probe()

    raw = tokenizer.decode(result.generated_ids, skip_special_tokens=False)
    parsed = ChatTemplate.parse_assistant_output(raw)
    raw_content = parsed["content"] or result.generated_text.strip()

    if cb.abstained and cb.decision is not None:
        dec = cb.decision
        m_dict = result.metrics.to_dict()
        rec_id = _log_public_turn(
            reply=dec.message,
            abstained=True,
            reason=dec.reason,
            raw_entropy=dec.mean_raw_entropy,
            raw_top1=dec.mean_raw_top1,
            raw_preview=raw_content[:260],
            cits=citations,
            lang=dec.language,
            metrics_dict=m_dict,
        )
        emit("token", {"token": dec.message, "token_id": -1, "step": 0, "prob": 1.0, "elapsed_ms": 0.0})
        payload = {
            "request_id": req_id,
            "record_id": rec_id,
            "session_id": pub_sid,
            "model_id": target_id,
            "model_name": model_name,
            "param_count": param_count,
            "content": dec.message,
            "abstained": True,
            "calibration": dec.to_dict(),
            "raw_preview": raw_content[:260],
            "metrics": m_dict,
        }
        emit("done", payload)
        return payload

    # Confident reply: trim incomplete trailing sentence if stopped mid-thought
    final_content = raw_content
    if cb.midstream_cut or result.metrics.stopped_by == "max_new_tokens":
        final_content = trim_to_clean_sentence(final_content)

    dec_dict = (
        cb.decision.to_dict()
        if cb.decision is not None
        else {
            "abstained": False,
            "reason": "confident",
            "mean_raw_entropy": result.metrics.mean_raw_entropy,
            "mean_raw_top1": result.metrics.mean_raw_top1_prob,
            "language": detect_language(user_text),
            "badge": "",
            "suggestions": [],
        }
    )
    m_dict = result.metrics.to_dict()
    rec_id = _log_public_turn(
        reply=final_content,
        abstained=False,
        reason=dec_dict.get("reason", "confident"),
        raw_entropy=dec_dict.get("mean_raw_entropy"),
        raw_top1=dec_dict.get("mean_raw_top1"),
        raw_preview="",
        cits=citations,
        lang=dec_dict.get("language", detect_language(user_text)),
        metrics_dict=m_dict,
    )
    payload = {
        "request_id": req_id,
        "record_id": rec_id,
        "session_id": pub_sid,
        "model_id": target_id,
        "model_name": model_name,
        "param_count": param_count,
        "content": final_content,
        "abstained": False,
        "calibration": dec_dict,
        "citations": citations,
        "raw_preview": "",
        "metrics": m_dict,
    }
    emit("done", payload)
    return payload


# ── Quantitative Evaluation & Side-by-Side Arena ──────────────────────────────

def evaluate_model_on_dataset(
    project,
    *,
    model_id: str,
    dataset_id: str,
    max_chunks: int = 32,
    sample_prompts: list[str] | None = None,
) -> dict:
    """Measure loss, perplexity, and bits-per-character (BPC) on a project dataset."""
    model, tokenizer, manifest, arch = load_model_bundle(project, model_id)
    ds = DatasetStore(project.data_dir()).open(dataset_id)

    texts = [text for _, text in ds.stream() if text.strip()]
    if not texts:
        raise ValueError(f"dataset {dataset_id!r} is empty")

    total_chars = 0
    token_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_id", 3)
    max_seq = int(manifest.get("config", {}).get("max_seq_len", 256))
    chunk_len = min(max_seq, 256)
    target_tokens = (max_chunks + 2) * (chunk_len + 1)

    for text in texts:
        ids = tokenizer.encode(text)
        if not ids:
            continue
        token_ids.extend(ids)
        token_ids.append(eos_id)
        total_chars += len(text)
        if len(token_ids) >= target_tokens:
            break

    if len(token_ids) < 8:
        raise ValueError("dataset has too few tokens to evaluate")

    eff_chunk = min(chunk_len, len(token_ids) - 1)
    n_chunks = min(max_chunks, max(1, (len(token_ids) - 1) // eff_chunk))
    chars_per_token = total_chars / max(1, len(token_ids))

    t0 = time.monotonic()
    losses: list[float] = []
    tokens_evaluated = 0

    if arch == AION_LM_ARCH:
        import torch
        dev = next(model.parameters()).device
        model.eval()
        with torch.inference_mode():
            for i in range(n_chunks):
                s = i * eff_chunk
                x = torch.tensor([token_ids[s : s + eff_chunk]], dtype=torch.long, device=dev)
                y = torch.tensor([token_ids[s + 1 : s + 1 + eff_chunk]], dtype=torch.long, device=dev)
                _, loss = model(x, targets=y)
                losses.append(float(loss.item()))
                tokens_evaluated += eff_chunk
    else:
        from aion.gpt.loss import CausalLanguageModelLoss
        from aion.nn.tensor import no_grad
        loss_fn = CausalLanguageModelLoss()
        model.eval()
        with no_grad():
            for i in range(n_chunks):
                s = i * eff_chunk
                x = np.array([token_ids[s : s + eff_chunk]], dtype=np.int32)
                y = np.array([token_ids[s + 1 : s + 1 + eff_chunk]], dtype=np.int32)
                logits, _ = model(x)
                loss = loss_fn(logits, y)
                losses.append(float(np.asarray(loss.data).item()))
                tokens_evaluated += eff_chunk

    elapsed = time.monotonic() - t0
    mean_loss = float(np.mean(losses))
    perplexity = math.exp(min(mean_loss, 20.0))
    bpc = (mean_loss / math.log(2.0)) / max(1e-6, chars_per_token)

    # Optional qualitative prompt probe
    probes = []
    if sample_prompts:
        gen = build_generator(model, tokenizer, arch, seed=42)
        stop_ids = ChatTemplate.stop_token_ids(tokenizer)
        for p in sample_prompts[:5]:
            formatted = ChatTemplate.render_prompt(
                [{"role": "user", "content": p}],
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                add_generation_prompt=True,
            )
            res = gen.generate(
                formatted,
                GenerationConfig(
                    strategy="greedy",
                    max_new_tokens=64,
                    max_context_len=max_seq,
                    stop_token_ids=stop_ids,
                    stop_sequences=ChatTemplate.stop_sequences(),
                ),
            )
            probes.append({
                "prompt": p,
                "output": res.generated_text.strip(),
                "tokens_per_sec": res.metrics.tokens_per_sec,
            })

    eval_id = f"eval-{uuid.uuid4().hex[:8]}"
    report = {
        "id": eval_id,
        "model_id": model_id,
        "model_name": manifest.get("name", model_id),
        "architecture": arch,
        "param_count": manifest.get("param_count", 0),
        "dataset_id": dataset_id,
        "tokens_evaluated": tokens_evaluated,
        "chunks": n_chunks,
        "chars_per_token": round(chars_per_token, 4),
        "loss": round(mean_loss, 6),
        "perplexity": round(perplexity, 4),
        "bits_per_char": round(bpc, 4),
        "eval_time_s": round(elapsed, 3),
        "probes": probes,
        "created_at": now_iso(),
    }
    eval_dir = project.dir("evaluations")
    (eval_dir / f"{eval_id}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def list_project_evaluations(project) -> list[dict]:
    eval_dir = project.dir("evaluations")
    if not eval_dir.is_dir():
        return []
    reports = []
    for f in eval_dir.glob("*.json"):
        try:
            reports.append(json.loads(f.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    reports.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return reports


def compare_two_models(
    project,
    *,
    model_a_id: str,
    model_b_id: str,
    prompt: str,
    system_prompt: str | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> dict:
    """Run the same chat prompt through two models and return side-by-side results."""
    sys_p = DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt
    results = {}
    for slot, mid in (("a", model_a_id), ("b", model_b_id)):
        model, tokenizer, manifest, arch = load_model_bundle(project, mid)
        gen = build_generator(model, tokenizer, arch, seed=42)
        max_ctx = int(manifest.get("config", {}).get("max_seq_len", 512))
        formatted = ChatTemplate.render_prompt(
            [{"role": "user", "content": prompt}],
            system_prompt=sys_p,
            add_generation_prompt=True,
        )
        eff_strategy = "greedy" if temperature <= 0.01 else "top_p"
        res = gen.generate(
            formatted,
            GenerationConfig(
                strategy=eff_strategy,
                temperature=max(0.05, float(temperature)),
                top_p=0.9 if eff_strategy != "greedy" else 1.0,
                repetition_penalty=1.12,
                max_new_tokens=max(1, min(int(max_new_tokens), max(16, max_ctx - 8))),
                max_context_len=max_ctx,
                stop_token_ids=ChatTemplate.stop_token_ids(tokenizer),
                stop_sequences=ChatTemplate.stop_sequences(),
            ),
        )
        raw = tokenizer.decode(res.generated_ids, skip_special_tokens=False)
        parsed = ChatTemplate.parse_assistant_output(raw)
        results[slot] = {
            "model_id": mid,
            "model_name": manifest.get("name", mid),
            "architecture": arch,
            "param_count": manifest.get("param_count", 0),
            "stage": manifest.get("stage", "pretrain"),
            "output": parsed["content"] or res.generated_text.strip(),
            "thinking": parsed["thinking"],
            "metrics": res.metrics.to_dict(),
        }
    return {"prompt": prompt, "a": results["a"], "b": results["b"]}
