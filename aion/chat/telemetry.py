"""aion.chat.telemetry — Automatic discussion recording & training-gap flywheel.

Records every conversation turn across both local and online sessions into an
append-only, crash-safe, thread-safe JSONL log inside the project's private
``telemetry/`` directory (git-ignored under ``/workspace/``):

- ``discussions.jsonl`` — one JSON record per turn (user prompt, model reply,
  neural uncertainty ``raw_entropy`` / ``raw_top1_prob``, abstention reason,
  raw probe preview, RAG citations, timing, language, and anonymized source
  metadata: ``local`` vs ``online``).
- ``annotations.jsonl`` — append-only stream of 👍/👎 user feedback and founder
  review decisions (``approved_sft``, ``corrected_dpo`` with ``ideal_reply``,
  ``ignored``) merged cleanly by ``record_id`` on read so concurrent requests
  never corrupt the log.

Optional cloud-friendly durability via environment variables:
- ``AION_TELEMETRY_DIR``: mirror/store JSONL files in a custom persistent volume.
- ``AION_TELEMETRY_WEBHOOK_URL``: non-blocking background POST of each turn JSON
  to an external collector when hosted on ephemeral cloud containers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from aion.chat.template import DEFAULT_SYSTEM_PROMPT
from aion.util import now_iso

_WRITE_LOCK = threading.Lock()

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]{3,}")
_GAP_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "could", "should", "would", "will", "about", "into",
    "your", "you", "our", "their", "they", "them", "been", "being", "also",
    "please", "tell", "give", "explain", "define", "know", "just", "okay",
    "hello", "hey", "hi", "bonjour", "salut", "les", "des", "une", "que",
    "qui", "dans", "pour", "par", "sur", "avec", "est", "sont", "quoi",
    "comment", "quel", "quelle", "mon", "ton", "votre", "moi", "pas", "plus",
})


def anonymize_client(ip: str | None) -> str:
    """Return a short non-reversible visitor hash (no raw IP stored)."""
    raw = (ip or "").strip()
    if not raw:
        return "anon"
    salt = os.environ.get("AION_TELEMETRY_SALT", "aion-sovereign-v1")
    return hashlib.sha256(f"{salt}:{raw}".encode("utf-8")).hexdigest()[:12]


def classify_request_source(
    *,
    client_ip: str = "",
    host_header: str = "",
    forwarded_for: str = "",
    cf_ip: str = "",
) -> tuple[str, str]:
    """Classify a request as ``'local'`` or ``'online'`` and return ``(source, client_hash)``.

    Requests arriving via Cloudflare Tunnel (``CF-Connecting-IP``), ngrok /
    reverse proxies (``X-Forwarded-For``), or non-loopback hosts/IPs are
    automatically tagged ``'online'``.
    """
    real_ip = (cf_ip or "").strip() or (forwarded_for.split(",")[0].strip() if forwarded_for else "") or (client_ip or "").strip()
    host_only = (host_header or "").split(":")[0].strip().lower()
    local_ips = {"127.0.0.1", "::1", "localhost", ""}
    local_hosts = {"127.0.0.1", "::1", "localhost", ""}

    is_online = bool(cf_ip.strip()) or bool(forwarded_for.strip())
    if not is_online and real_ip and real_ip not in local_ips:
        is_online = True
    if not is_online and host_only and host_only not in local_hosts:
        is_online = True

    source = "online" if is_online else "local"
    return source, anonymize_client(real_ip or host_only or "local")


def _post_webhook_async(url: str, payload: dict) -> None:
    """Fire-and-forget JSON POST so external cloud logging never delays chat."""
    def _send() -> None:
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "User-Agent": "AION-Telemetry/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass

    threading.Thread(target=_send, daemon=True).start()


class DiscussionRecorder:
    """Append-only JSONL discussion store, gap analyzer, and flywheel exporter."""

    def __init__(self, telemetry_dir: Path) -> None:
        self.dir = Path(telemetry_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "discussions.jsonl"
        self.ann_path = self.dir / "annotations.jsonl"

        mirror_env = (os.environ.get("AION_TELEMETRY_DIR") or "").strip()
        self._mirror_dir = Path(mirror_env) if mirror_env else None
        if self._mirror_dir is not None and self._mirror_dir.resolve() != self.dir.resolve():
            self._mirror_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._mirror_dir = None

    def _append_jsonl(self, filename: str, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _WRITE_LOCK:
            with (self.dir / filename).open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            if self._mirror_dir is not None:
                with (self._mirror_dir / filename).open("a", encoding="utf-8") as mfh:
                    mfh.write(line)
                    mfh.flush()

    def record_turn(
        self,
        *,
        session_id: str,
        user_message: str,
        assistant_reply: str,
        model_id: str,
        model_name: str = "",
        param_count: int = 0,
        surface: str = "public",            # "public" | "research_os"
        source: str = "local",              # "local" | "online"
        client_hash: str = "local",
        host: str = "",
        turn_index: int = 1,
        abstained: bool = False,
        calibration_reason: str = "confident",
        raw_entropy: float | None = None,
        raw_top1_prob: float | None = None,
        raw_preview: str = "",
        citations: list[dict] | None = None,
        language: str = "en",
        metrics: dict | None = None,
        request_id: str = "",
    ) -> dict:
        """Append a single completed chat turn and return its stored record."""
        rec_id = f"rec-{uuid.uuid4().hex[:12]}"
        m = metrics or {}
        needs_review = bool(
            abstained
            or (raw_entropy is not None and raw_entropy >= 1.85)
            or (raw_top1_prob is not None and raw_top1_prob < 0.62)
        )
        record = {
            "id": rec_id,
            "timestamp": now_iso(),
            "session_id": (session_id or f"pub-{uuid.uuid4().hex[:8]}")[:64],
            "turn_index": int(turn_index),
            "surface": surface,
            "source": "online" if source == "online" else "local",
            "client_hash": client_hash or "anon",
            "host": (host or "")[:120],
            "request_id": request_id,
            "model_id": model_id,
            "model_name": model_name or model_id,
            "param_count": int(param_count or 0),
            "language": language or "en",
            "user_message": str(user_message or "")[:4000],
            "assistant_reply": str(assistant_reply or "")[:6000],
            "abstained": bool(abstained),
            "calibration_reason": calibration_reason or "confident",
            "raw_entropy": round(float(raw_entropy), 4) if raw_entropy is not None else None,
            "raw_top1_prob": round(float(raw_top1_prob), 4) if raw_top1_prob is not None else None,
            "raw_preview": str(raw_preview or "")[:400],
            "citations": [
                {"dataset_id": c.get("dataset_id", ""), "doc_id": c.get("doc_id", "")}
                for c in (citations or [])
            ],
            "generated_tokens": int(m.get("generated_tokens") or 0),
            "tokens_per_sec": float(m.get("tokens_per_sec") or 0.0),
            "generation_time_s": float(m.get("generation_time_s") or 0.0),
            "stopped_by": str(m.get("stopped_by") or ""),
            "needs_review": needs_review,
        }
        self._append_jsonl("discussions.jsonl", record)

        webhook = (os.environ.get("AION_TELEMETRY_WEBHOOK_URL") or "").strip()
        if webhook.startswith(("http://", "https://")):
            _post_webhook_async(webhook, record)

        return record

    def set_feedback(self, record_id: str, rating: str | None) -> dict:
        """Record a visitor/user 👍 ('up') or 👎 ('down') rating for ``record_id``."""
        if not record_id or not isinstance(record_id, str):
            raise ValueError("record_id is required")
        if rating not in ("up", "down", None):
            raise ValueError("rating must be 'up', 'down', or null")
        if not self._record_exists(record_id):
            raise KeyError(f"unknown record_id {record_id!r}")
        ev = {
            "type": "feedback",
            "record_id": record_id,
            "rating": rating,
            "timestamp": now_iso(),
        }
        self._append_jsonl("annotations.jsonl", ev)
        return ev

    def set_review(
        self,
        record_id: str,
        *,
        status: str,
        ideal_reply: str | None = None,
        notes: str | None = None,
    ) -> dict:
        """Record a founder training-review decision on ``record_id``."""
        if not record_id or not isinstance(record_id, str):
            raise ValueError("record_id is required")
        if status not in ("pending", "approved_sft", "corrected_dpo", "ignored"):
            raise ValueError("status must be pending | approved_sft | corrected_dpo | ignored")
        if status == "corrected_dpo" and not (ideal_reply or "").strip():
            raise ValueError("ideal_reply is required when status='corrected_dpo'")
        if not self._record_exists(record_id):
            raise KeyError(f"unknown record_id {record_id!r}")
        ev = {
            "type": "review",
            "record_id": record_id,
            "review_status": status,
            "ideal_reply": (ideal_reply or "").strip() or None,
            "review_notes": (notes or "").strip() or None,
            "timestamp": now_iso(),
        }
        self._append_jsonl("annotations.jsonl", ev)
        return ev

    def _record_exists(self, record_id: str) -> bool:
        if not self.log_path.is_file():
            return False
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if record_id in line:
                try:
                    if json.loads(line).get("id") == record_id:
                        return True
                except json.JSONDecodeError:
                    continue
        return False

    def _load_merged(self) -> list[dict]:
        """Read all logged turns and merge their latest feedback & review annotations."""
        if not self.log_path.is_file():
            return []
        records: list[dict] = []
        by_id: dict[str, dict] = {}
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec.setdefault("user_feedback", None)
            rec.setdefault("review_status", "pending")
            rec.setdefault("ideal_reply", None)
            rec.setdefault("review_notes", None)
            records.append(rec)
            if "id" in rec:
                by_id[rec["id"]] = rec

        if self.ann_path.is_file():
            for line in self.ann_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                target = by_id.get(ev.get("record_id", ""))
                if target is None:
                    continue
                if ev.get("type") == "feedback":
                    target["user_feedback"] = ev.get("rating")
                    if ev.get("rating") == "down":
                        target["needs_review"] = True
                elif ev.get("type") == "review":
                    target["review_status"] = ev.get("review_status", "pending")
                    if ev.get("ideal_reply") is not None:
                        target["ideal_reply"] = ev.get("ideal_reply")
                    if ev.get("review_notes") is not None:
                        target["review_notes"] = ev.get("review_notes")
        return records

    def list_records(
        self,
        *,
        limit: int = 200,
        source: str | None = None,
        surface: str | None = None,
        session_id: str | None = None,
        only_flagged: bool = False,
        review_status: str | None = None,
    ) -> list[dict]:
        """Return matching discussion turns, newest first."""
        rows = self._load_merged()
        out: list[dict] = []
        for r in rows:
            if source and r.get("source") != source:
                continue
            if surface and r.get("surface") != surface:
                continue
            if session_id and r.get("session_id") != session_id:
                continue
            if review_status and r.get("review_status") != review_status:
                continue
            if only_flagged:
                flagged = bool(
                    r.get("abstained")
                    or r.get("user_feedback") == "down"
                    or r.get("needs_review")
                )
                if not flagged:
                    continue
            out.append(r)
        out.reverse()
        return out[: max(1, int(limit))]

    def list_sessions(self, *, limit: int = 50, source: str | None = None) -> list[dict]:
        """Group turns into complete chronological multi-turn discussions."""
        rows = self._load_merged()
        grouped: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if source and r.get("source") != source:
                continue
            grouped[r.get("session_id", r.get("id", "unknown"))].append(r)

        sessions: list[dict] = []
        for sid, turns in grouped.items():
            turns.sort(key=lambda t: (t.get("timestamp", ""), t.get("turn_index", 0)))
            abstained_n = sum(1 for t in turns if t.get("abstained"))
            down_n = sum(1 for t in turns if t.get("user_feedback") == "down")
            up_n = sum(1 for t in turns if t.get("user_feedback") == "up")
            sessions.append({
                "session_id": sid,
                "source": turns[0].get("source", "local"),
                "surface": turns[0].get("surface", "public"),
                "client_hash": turns[0].get("client_hash", "anon"),
                "model_name": turns[-1].get("model_name", ""),
                "started_at": turns[0].get("timestamp", ""),
                "updated_at": turns[-1].get("timestamp", ""),
                "turn_count": len(turns),
                "abstained_count": abstained_n,
                "thumbs_up": up_n,
                "thumbs_down": down_n,
                "first_prompt": turns[0].get("user_message", "")[:140],
                "turns": turns,
            })
        sessions.sort(key=lambda s: s["updated_at"], reverse=True)
        return sessions[: max(1, int(limit))]

    def analyze_training_gaps(self) -> dict:
        """Compute discussion metrics & surface concrete gaps for the next training run."""
        rows = self._load_merged()
        total = len(rows)
        if total == 0:
            return {
                "total_turns": 0,
                "total_sessions": 0,
                "local_turns": 0,
                "online_turns": 0,
                "unique_visitors": 0,
                "abstained_turns": 0,
                "abstention_rate": 0.0,
                "thumbs_up": 0,
                "thumbs_down": 0,
                "pending_review": 0,
                "ready_for_sft": 0,
                "ready_for_dpo": 0,
                "mean_raw_entropy": None,
                "mean_raw_top1_prob": None,
                "abstention_reasons": {},
                "languages": {},
                "models_used": {},
                "top_gap_keywords": [],
                "top_gap_prompts": [],
                "log_path": str(self.log_path),
            }

        sessions = {r.get("session_id") for r in rows}
        visitors = {r.get("client_hash") for r in rows}
        local_n = sum(1 for r in rows if r.get("source") == "local")
        online_n = sum(1 for r in rows if r.get("source") == "online")
        abstained_n = sum(1 for r in rows if r.get("abstained"))
        up_n = sum(1 for r in rows if r.get("user_feedback") == "up")
        down_n = sum(1 for r in rows if r.get("user_feedback") == "down")
        pending_n = sum(1 for r in rows if r.get("needs_review") and r.get("review_status") == "pending")

        ents = [r["raw_entropy"] for r in rows if r.get("raw_entropy") is not None]
        t1s = [r["raw_top1_prob"] for r in rows if r.get("raw_top1_prob") is not None]

        reasons = Counter(r.get("calibration_reason", "confident") for r in rows if r.get("abstained"))
        langs = Counter(r.get("language", "en") for r in rows)
        models = Counter(r.get("model_name", r.get("model_id", "")) for r in rows)

        # Extract recurring keywords & prompts where the model abstained, got 👎, or had high entropy
        gap_kw: Counter = Counter()
        gap_prompts: list[dict] = []
        for r in reversed(rows):
            is_gap = bool(
                r.get("abstained")
                or r.get("user_feedback") == "down"
                or (r.get("raw_entropy") is not None and r["raw_entropy"] >= 1.85)
            )
            if not is_gap:
                continue
            msg = r.get("user_message", "")
            for tok in _TOKEN_RE.findall(msg.lower()):
                if tok not in _GAP_STOPWORDS:
                    gap_kw[tok] += 1
            if len(gap_prompts) < 25:
                gap_prompts.append({
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "source": r["source"],
                    "user_message": msg,
                    "abstained": r["abstained"],
                    "reason": r["calibration_reason"],
                    "raw_entropy": r.get("raw_entropy"),
                    "raw_top1_prob": r.get("raw_top1_prob"),
                    "user_feedback": r.get("user_feedback"),
                    "review_status": r.get("review_status"),
                })

        fly = self.export_flywheel()
        return {
            "total_turns": total,
            "total_sessions": len(sessions),
            "local_turns": local_n,
            "online_turns": online_n,
            "unique_visitors": len(visitors),
            "abstained_turns": abstained_n,
            "abstention_rate": round(abstained_n / total, 4),
            "thumbs_up": up_n,
            "thumbs_down": down_n,
            "pending_review": pending_n,
            "ready_for_sft": fly["sft_count"],
            "ready_for_dpo": fly["dpo_count"],
            "mean_raw_entropy": round(sum(ents) / len(ents), 4) if ents else None,
            "mean_raw_top1_prob": round(sum(t1s) / len(t1s), 4) if t1s else None,
            "abstention_reasons": dict(reasons),
            "languages": dict(langs),
            "models_used": dict(models),
            "top_gap_keywords": [{"keyword": k, "count": c} for k, c in gap_kw.most_common(15)],
            "top_gap_prompts": gap_prompts,
            "log_path": str(self.log_path),
        }

    def export_flywheel(self) -> dict:
        """Convert approved/👍 turns into SFT and corrected turns into SFT + DPO pairs."""
        rows = self._load_merged()
        sft_records: list[dict] = []
        dpo_records: list[dict] = []

        for r in rows:
            user_msg = (r.get("user_message") or "").strip()
            if not user_msg:
                continue
            status = r.get("review_status", "pending")
            if status == "ignored":
                continue
            rating = r.get("user_feedback")
            reply = (r.get("assistant_reply") or "").strip()
            ideal = (r.get("ideal_reply") or "").strip()
            raw_prev = (r.get("raw_preview") or "").strip()

            prompt_msgs = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]

            if status == "corrected_dpo" and ideal:
                sft_records.append({
                    "source": "telemetry-flywheel-corrected",
                    "record_id": r["id"],
                    "session_id": r.get("session_id", ""),
                    "messages": prompt_msgs + [{"role": "assistant", "content": ideal}],
                })
                rejected = raw_prev if (r.get("abstained") and raw_prev) else reply
                if rejected and rejected != ideal:
                    dpo_records.append({
                        "source": "telemetry-flywheel-dpo",
                        "record_id": r["id"],
                        "session_id": r.get("session_id", ""),
                        "prompt_messages": prompt_msgs,
                        "chosen": ideal,
                        "rejected": rejected,
                    })
            elif (status == "approved_sft" or rating == "up") and reply and not r.get("abstained"):
                sft_records.append({
                    "source": "telemetry-flywheel-approved",
                    "record_id": r["id"],
                    "session_id": r.get("session_id", ""),
                    "messages": prompt_msgs + [{"role": "assistant", "content": reply}],
                })

        return {
            "sft": sft_records,
            "dpo": dpo_records,
            "sft_count": len(sft_records),
            "dpo_count": len(dpo_records),
        }
