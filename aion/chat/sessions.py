"""ConversationStore — persistent project-scoped chat threads & feedback flywheel.

Each conversation lives as a JSON document under:
    ``workspace/projects/<project_id>/conversations/<session_id>.json``

Users can rate any assistant message (thumbs up / thumbs down) and optionally
provide an ideal reply.  ``export_flywheel()`` turns those ratings directly
into SFT conversations and DPO preference pairs so every interaction improves
the next AION model version.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from aion.util import now_iso

from .template import DEFAULT_SYSTEM_PROMPT


class SessionNotFound(Exception):
    pass


class ConversationStore:
    """Create, list, read, update, rate, and export chat conversations."""

    def __init__(self, conversations_dir: Path) -> None:
        self.conversations_dir = Path(conversations_dir)

    def _path(self, session_id: str) -> Path:
        return self.conversations_dir / f"{session_id}.json"

    def _write(self, session: dict) -> dict:
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        session["updated_at"] = now_iso()
        path = self._path(session["id"])
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return session

    def create(
        self,
        title: str = "New chat",
        *,
        model_id: str = "",
        system_prompt: str | None = None,
    ) -> dict:
        sid = f"chat-{uuid.uuid4().hex[:10]}"
        ts = now_iso()
        session = {
            "id": sid,
            "title": (title or "New chat").strip(),
            "model_id": model_id,
            "system_prompt": DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt,
            "messages": [],
            "created_at": ts,
            "updated_at": ts,
        }
        return self._write(session)

    def get(self, session_id: str) -> dict:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(f"no conversation {session_id!r}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        if not self.conversations_dir.is_dir():
            return []
        items = []
        for f in self.conversations_dir.glob("*.json"):
            try:
                s = json.loads(f.read_text(encoding="utf-8"))
                items.append({
                    "id": s["id"],
                    "title": s.get("title", "Chat"),
                    "model_id": s.get("model_id", ""),
                    "message_count": len(s.get("messages", [])),
                    "created_at": s.get("created_at", ""),
                    "updated_at": s.get("updated_at", ""),
                })
            except (json.JSONDecodeError, OSError, KeyError):
                pass
        items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return items

    def update(self, session_id: str, **fields) -> dict:
        session = self.get(session_id)
        for key in ("title", "model_id", "system_prompt"):
            if key in fields and fields[key] is not None:
                session[key] = fields[key]
        return self._write(session)

    def append_message(self, session_id: str, message: dict) -> dict:
        session = self.get(session_id)
        msg = dict(message)
        msg.setdefault("created_at", now_iso())
        session["messages"].append(msg)
        # Auto-title from the first user turn if still default
        if (
            msg.get("role") == "user"
            and session.get("title") in ("", "New chat")
            and msg.get("content")
        ):
            snippet = " ".join(str(msg["content"]).split())[:52]
            session["title"] = snippet + ("…" if len(str(msg["content"])) > 52 else "")
        return self._write(session)

    def set_feedback(
        self,
        session_id: str,
        message_index: int,
        rating: str | None,
        ideal_reply: str | None = None,
    ) -> dict:
        if rating not in ("up", "down", None):
            raise ValueError("rating must be 'up', 'down', or None")
        session = self.get(session_id)
        msgs = session["messages"]
        if not (0 <= message_index < len(msgs)):
            raise IndexError(f"message_index {message_index} out of range")
        msgs[message_index]["feedback"] = rating
        if ideal_reply is not None:
            msgs[message_index]["ideal_reply"] = ideal_reply
        return self._write(session)

    def clear_messages(self, session_id: str) -> dict:
        session = self.get(session_id)
        session["messages"] = []
        return self._write(session)

    def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(f"no conversation {session_id!r}")
        path.unlink()

    def export_flywheel(self) -> dict:
        """Convert rated conversations into SFT conversations & DPO preference pairs."""
        sft_records: list[dict] = []
        dpo_records: list[dict] = []
        if not self.conversations_dir.is_dir():
            return {"sft": sft_records, "dpo": dpo_records}

        for f in sorted(self.conversations_dir.glob("*.json")):
            try:
                s = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            sys_prompt = s.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
            msgs = s.get("messages", [])
            for idx, msg in enumerate(msgs):
                if msg.get("role") != "assistant":
                    continue
                prefix = [{"role": "system", "content": sys_prompt}] + [
                    {"role": m["role"], "content": m.get("content", "")}
                    for m in msgs[:idx]
                    if m.get("role") in ("user", "assistant", "tool")
                ]
                rating = msg.get("feedback")
                ideal = (msg.get("ideal_reply") or "").strip()
                if rating == "up" and msg.get("content", "").strip():
                    sft_records.append({
                        "session_id": s["id"],
                        "messages": prefix + [{"role": "assistant", "content": msg["content"]}],
                    })
                elif rating == "down" and ideal:
                    dpo_records.append({
                        "session_id": s["id"],
                        "prompt_messages": prefix,
                        "chosen": ideal,
                        "rejected": msg.get("content", ""),
                    })
                    sft_records.append({
                        "session_id": s["id"],
                        "messages": prefix + [{"role": "assistant", "content": ideal}],
                    })

        return {
            "sft": sft_records,
            "dpo": dpo_records,
            "sft_count": len(sft_records),
            "dpo_count": len(dpo_records),
        }
