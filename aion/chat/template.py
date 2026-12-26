"""AION Chat Template — canonical multi-turn prompt, thinking, and tool format.

Format
------
    <|system|>You are AION, an independent AI assistant.<|eot|>
    <|user|>Hello!<|eot|>
    <|assistant|><|think|>...optional reasoning...<|/think|>Hi! How can I help?<|eot|>

Special tokens are registered atomically in ``ByteLevelBPETokenizer`` via
``CHAT_SPECIAL_TOKENS`` so they always encode as single ids and generation
stops cleanly on ``<|eot|>``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from aion.engine.posttrain import DPOPair, IGNORE_INDEX, SFTExample
from aion.util import now_iso

SYS_TOK = "<|system|>"
USER_TOK = "<|user|>"
ASST_TOK = "<|assistant|>"
EOT_TOK = "<|eot|>"
THINK_START = "<|think|>"
THINK_END = "<|/think|>"
TOOL_START = "<|tool|>"
TOOL_END = "<|/tool|>"
TOOL_RES_START = "<|tool_result|>"
TOOL_RES_END = "<|/tool_result|>"

DEFAULT_SYSTEM_PROMPT = (
    "You are AION, an independent AI assistant built from scratch. "
    "Be clear, accurate, concise, and honest about what you know."
)

_THINK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_TOOL_RE = re.compile(r"<\|tool\|>(.*?)<\|/tool\|>", re.DOTALL)


@dataclass
class ChatMessage:
    role: str                                # "system" | "user" | "assistant" | "tool"
    content: str
    thinking: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    tool_name: str = ""
    citations: list[dict] = field(default_factory=list)
    feedback: str | None = None              # "up" | "down" | None
    ideal_reply: str | None = None
    metrics: dict | None = None
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChatMessage":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


class ChatTemplate:
    """Canonical renderer, parser, and SFT/DPO encoder for AION conversations."""

    @staticmethod
    def render_prompt(
        messages: list[dict | ChatMessage],
        *,
        system_prompt: str | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        rag_context: str = "",
        tools_spec: str = "",
    ) -> str:
        """Render a list of chat messages into AION's canonical prompt string."""
        parts: list[str] = []

        sys_text = (system_prompt or "").strip()
        extras: list[str] = []
        if tools_spec.strip():
            extras.append(tools_spec.strip())
        if rag_context.strip():
            extras.append(rag_context.strip())
        if extras:
            sys_text = (sys_text + "\n\n" + "\n\n".join(extras)).strip()

        has_explicit_sys = any(
            (m.role if isinstance(m, ChatMessage) else m.get("role")) == "system"
            for m in messages
        )
        if sys_text and not has_explicit_sys:
            parts.append(f"{SYS_TOK}{sys_text}{EOT_TOK}")

        for m in messages:
            role = m.role if isinstance(m, ChatMessage) else m.get("role", "user")
            content = m.content if isinstance(m, ChatMessage) else str(m.get("content", ""))
            thinking = m.thinking if isinstance(m, ChatMessage) else str(m.get("thinking", ""))
            if role == "system":
                combined = content.strip()
                if extras:
                    combined = (combined + "\n\n" + "\n\n".join(extras)).strip()
                    extras = []
                parts.append(f"{SYS_TOK}{combined}{EOT_TOK}")
            elif role == "user":
                parts.append(f"{USER_TOK}{content}{EOT_TOK}")
            elif role == "tool":
                name = m.tool_name if isinstance(m, ChatMessage) else str(m.get("tool_name", ""))
                prefix = f"{name}: " if name else ""
                parts.append(f"{TOOL_RES_START}{prefix}{content}{TOOL_RES_END}")
            elif role == "assistant":
                body = f"{THINK_START}{thinking}{THINK_END}{content}" if thinking else content
                parts.append(f"{ASST_TOK}{body}{EOT_TOK}")

        if add_generation_prompt:
            parts.append(f"{ASST_TOK}{THINK_START}" if enable_thinking else ASST_TOK)
        return "".join(parts)

    @staticmethod
    def encode_sft_example(
        messages: list[dict | ChatMessage],
        tokenizer,
        *,
        max_seq_len: int = 1024,
    ) -> SFTExample | None:
        """Encode a multi-turn conversation with loss masked to assistant turns only.

        Every token belonging to system, user, tool results, and role headers
        receives ``IGNORE_INDEX`` (-100) in ``target_ids``. Only tokens inside
        assistant responses and their closing ``<|eot|>`` contribute to loss.
        """
        full_ids: list[int] = []
        loss_mask: list[bool] = []  # True where token at index i should be predicted

        for m in messages:
            role = m.role if isinstance(m, ChatMessage) else m.get("role", "user")
            content = m.content if isinstance(m, ChatMessage) else str(m.get("content", ""))
            thinking = m.thinking if isinstance(m, ChatMessage) else str(m.get("thinking", ""))

            if role == "system":
                seg = tokenizer.encode(f"{SYS_TOK}{content}{EOT_TOK}")
                full_ids.extend(seg)
                loss_mask.extend([False] * len(seg))
            elif role == "user":
                seg = tokenizer.encode(f"{USER_TOK}{content}{EOT_TOK}")
                full_ids.extend(seg)
                loss_mask.extend([False] * len(seg))
            elif role == "tool":
                seg = tokenizer.encode(f"{TOOL_RES_START}{content}{TOOL_RES_END}")
                full_ids.extend(seg)
                loss_mask.extend([False] * len(seg))
            elif role == "assistant":
                hdr = tokenizer.encode(ASST_TOK)
                body_str = f"{THINK_START}{thinking}{THINK_END}{content}{EOT_TOK}" if thinking else f"{content}{EOT_TOK}"
                body = tokenizer.encode(body_str)
                full_ids.extend(hdr)
                loss_mask.extend([False] * len(hdr))
                full_ids.extend(body)
                loss_mask.extend([True] * len(body))

        if len(full_ids) < 2:
            return None

        # Next-token shift: input_ids[i] predicts full_ids[i + 1]
        max_total = max_seq_len + 1
        full_ids = full_ids[:max_total]
        loss_mask = loss_mask[:max_total]

        input_ids = full_ids[:-1]
        target_ids = [
            tok if mask else IGNORE_INDEX
            for tok, mask in zip(full_ids[1:], loss_mask[1:])
        ]
        if not any(t != IGNORE_INDEX for t in target_ids):
            return None
        return SFTExample(input_ids=input_ids, target_ids=target_ids)

    @staticmethod
    def encode_dpo_pair(
        prompt_messages: list[dict | ChatMessage],
        chosen_reply: str,
        rejected_reply: str,
        tokenizer,
        *,
        max_seq_len: int = 1024,
    ) -> DPOPair | None:
        """Build a masked ``DPOPair`` from prompt messages + chosen/rejected replies."""
        chosen_msgs = list(prompt_messages) + [{"role": "assistant", "content": chosen_reply}]
        rejected_msgs = list(prompt_messages) + [{"role": "assistant", "content": rejected_reply}]
        c_ex = ChatTemplate.encode_sft_example(chosen_msgs, tokenizer, max_seq_len=max_seq_len)
        r_ex = ChatTemplate.encode_sft_example(rejected_msgs, tokenizer, max_seq_len=max_seq_len)
        if c_ex is None or r_ex is None:
            return None
        return DPOPair(
            chosen_input_ids=c_ex.input_ids,
            chosen_target_ids=c_ex.target_ids,
            rejected_input_ids=r_ex.input_ids,
            rejected_target_ids=r_ex.target_ids,
        )

    @staticmethod
    def parse_assistant_output(raw_text: str, *, started_in_think: bool = False) -> dict:
        """Separate optional ``<|think|>`` trace, ``<|tool|>`` calls, and clean reply."""
        text = raw_text
        if started_in_think and THINK_START not in text and THINK_END in text:
            text = THINK_START + text

        thinking_blocks = _THINK_RE.findall(text)
        thinking = "\n".join(b.strip() for b in thinking_blocks if b.strip())
        cleaned = _THINK_RE.sub("", text)

        tool_calls: list[dict] = []
        for match in _TOOL_RE.findall(cleaned):
            raw_call = match.strip()
            try:
                parsed = json.loads(raw_call)
                if isinstance(parsed, dict) and "name" in parsed:
                    tool_calls.append(parsed)
            except json.JSONDecodeError:
                tool_calls.append({"raw": raw_call})
        cleaned = _TOOL_RE.sub("", cleaned)

        # Strip any stray special control markers if decoded with skip_special_tokens=False
        for tok in (SYS_TOK, USER_TOK, ASST_TOK, EOT_TOK, THINK_START, THINK_END,
                    TOOL_START, TOOL_END, TOOL_RES_START, TOOL_RES_END):
            cleaned = cleaned.replace(tok, "")

        return {
            "content": cleaned.strip(),
            "thinking": thinking,
            "tool_calls": tool_calls,
        }

    @staticmethod
    def stop_token_ids(tokenizer) -> list[int]:
        """Return all special token ids that should immediately terminate an assistant turn."""
        ids: list[int] = []
        for tok in (EOT_TOK, USER_TOK, SYS_TOK, "<eos>"):
            tid = tokenizer.token_to_id(tok) if hasattr(tokenizer, "token_to_id") else None
            if tid is not None and tid not in ids:
                ids.append(tid)
        if not ids and hasattr(tokenizer, "eos_id"):
            ids.append(tokenizer.eos_id)
        return ids

    @staticmethod
    def stop_sequences() -> list[str]:
        return [EOT_TOK, USER_TOK, "\nUser:", "\n<|user|>"]
