"""aion.chat.calibration — Epistemic self-awareness & selective generation guard.

Instead of letting a compact sovereign model hallucinate or loop on topics it
has not been deeply trained on yet, this module measures real neural-network
uncertainty signals from ``AionLM``'s pre-temperature logits:

1. **Raw Shannon entropy** ``H(p) = -sum(p * log p)`` and **raw top-1 prob**
   over an initial calibration probe window (default 16 tokens).
2. **Offline real-time boundary awareness** for live weather, market prices,
   breaking news, and live scores that a private offline model cannot verify.
3. **Degenerative loop & language-mismatch detection** before or during
   streaming, plus clean sentence-boundary trimming.
4. **Smart topic-shift context isolation** so unrelated previous turns never
   contaminate fresh questions on compact models (e.g. <= 300M params).

Every abstention returns transparent neural telemetry and clickable suggestions
for domains where the current checkpoint is genuinely reliable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ── Language detection (zero-dependency EN / FR) ──────────────────────────────

_FR_ACCENT_RE = re.compile(r"[éèêëàâçùûôîïœæÉÈÊËÀÂÇÙÛÔÎÏŒÆ]")
_FR_WORDS = {
    "bonjour", "bonsoir", "salut", "merci", "comment", "pourquoi", "quoi",
    "quel", "quelle", "quels", "quelles", "protéger", "proteger", "compte",
    "arnaque", "message", "je", "tu", "vous", "nous", "mon", "ma", "mes",
    "votre", "vos", "suis", "es", "est", "sont", "peux", "pouvez", "avec",
    "pour", "dans", "une", "des", "les", "aux", "qui", "que", "pas", "plus",
    "aujourd", "hui", "météo", "meteo", "prix", "quelle", "heure", "français",
}
_EN_WORDS = {
    "the", "is", "are", "was", "were", "what", "who", "how", "why", "where",
    "when", "can", "could", "should", "would", "have", "has", "this", "that",
    "these", "those", "with", "from", "about", "your", "you", "they", "their",
    "been", "here", "some", "into", "between", "process", "system", "model",
}


def detect_language(text: str) -> str:
    """Return ``'fr'`` if ``text`` is predominantly French, else ``'en'``."""
    raw = (text or "").strip()
    if not raw:
        return "en"
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", raw.lower())
    fr_hits = sum(1 for w in words if w in _FR_WORDS)
    en_hits = sum(1 for w in words if w in _EN_WORDS)
    accent_hits = len(_FR_ACCENT_RE.findall(raw))
    if fr_hits >= 2 and fr_hits >= en_hits:
        return "fr"
    if accent_hits >= 1 and fr_hits >= 1 and fr_hits >= en_hits:
        return "fr"
    if raw.lower().startswith(("bonjour", "salut", "bonsoir", "qui es-tu", "comment ")):
        return "fr"
    return "en"


# ── Offline real-time external fact detection ─────────────────────────────────

_REALTIME_PATTERNS = [
    re.compile(
        r"\b(weather|temperature|forecast|rain|raining|météo|meteo)\b.{0,40}"
        r"\b(today|now|right now|outside|tonight|tomorrow|currently|aujourd|maintenant|dehors)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(today'?s|current|live|latest|now|real[- ]?time)\b.{0,35}"
        r"\b(weather|météo|meteo|price|stock|bitcoin|btc|eth|ethereum|crypto|gold|usd|eur|fcfa|xaf|score|news|headlines?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(price|cours|prix|valeur|cost)\s+(of|du|de la|de l'|des)\s+"
        r"(bitcoin|btc|ethereum|eth|crypto|apple|tesla|nvidia|gold|oil|dollar|euro|stock)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(who won|qui a gagn[ée]|score of|match score|winning numbers?)\b.{0,45}"
        r"\b(today|yesterday|last night|202[5-9]|203\d|world cup|champions league|nba|nfl|match|game|hier|aujourd)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(what time is it|what is the current time|quelle heure est[- ]il|breaking news|latest news)\b",
        re.IGNORECASE,
    ),
]


def is_realtime_offline_query(user_text: str) -> bool:
    """Return True when the user asks for live external data unavailable offline."""
    text = (user_text or "").strip()
    if not text:
        return False
    return any(p.search(text) for p in _REALTIME_PATTERNS)


# ── Smart multi-turn context isolation for compact sovereign models ───────────

_FOLLOWUP_CUES = {
    "it", "its", "that", "this", "these", "those", "they", "them", "their",
    "he", "she", "him", "her", "more", "else", "again", "continue", "elaborate",
    "expand", "clarify", "example", "examples", "why", "how so", "really",
    "explain further", "tell me more", "what about", "and what", "also",
    "ça", "ca", "cela", "celui", "celle", "ceux", "plus", "encore", "exemple",
    "pourquoi", "continue", "explique", "précise", "precise",
}
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "for", "at", "by", "with", "about", "as", "from", "or", "and", "do", "does",
    "did", "can", "you", "me", "my", "i", "we", "what", "how", "who", "when",
    "where", "which", "please", "tell", "give", "define", "explain",
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "est",
    "sont", "je", "tu", "vous", "nous", "mon", "ma", "mes", "ce", "cette",
}


def _content_words(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", (text or "").lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _looks_like_followup(current_user: str, prev_messages: list[dict]) -> bool:
    """Return True if ``current_user`` refers back to the previous turn."""
    low = (current_user or "").strip().lower()
    if not low or not prev_messages:
        return False
    # Self-contained triage / pasted-content prompts ("Analyze this SMS: ...") are fresh turns
    if re.search(
        r"\b(analyze|analyse|check|verify|scan|evaluate|review|is)\s+(this|ce|cet|cette)\s+"
        r"(sms|message|email|text|link|url|whatsapp|alert|code)\b",
        low,
    ):
        return False
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", low)
    if any(w in _FOLLOWUP_CUES for w in words):
        # Standalone "what is X?" / "who is X?" without anaphora is fresh
        if not re.match(
            r"^(what|who|where|when)\s+(is|are|was|were)\s+(?!it\b|that\b|this\b|they\b|he\b|she\b)",
            low,
        ):
            return True
    for phrase in ("tell me more", "explain further", "what about", "how so", "give me an example"):
        if phrase in low:
            return True
    # Check lexical overlap with the immediately preceding user/assistant pair
    cur_cw = _content_words(low)
    if not cur_cw:
        return False
    prev_cw: set[str] = set()
    for m in prev_messages[-2:]:
        prev_cw |= _content_words(str(m.get("content") or ""))
    return len(cur_cw & prev_cw) >= 1


def select_clean_context(
    messages: list[dict],
    *,
    param_count: int = 0,
    max_msg_chars: int = 1200,
) -> list[dict]:
    """Sanitize history and prevent cross-topic context contamination.

    - Drops any previously abstained assistant turns (and their triggering user
      turn) so self-awareness guard cards never distort model weights.
    - For compact sovereign checkpoints (< 300M params), starts a clean context
      window whenever the user asks a fresh standalone question instead of a
      follow-up, eliminating topic bleed across turns.
    """
    cleaned: list[dict] = []
    # Walk forward while dropping abstained pairs cleanly
    for item in (messages or [])[-12:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        abstained = bool(item.get("abstained"))
        if role == "assistant" and abstained:
            # Drop the triggering user message right before this abstained reply
            if cleaned and cleaned[-1]["role"] == "user":
                cleaned.pop()
            continue
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content[:max_msg_chars]})

    if not cleaned or cleaned[-1]["role"] != "user":
        return cleaned

    if len(cleaned) == 1:
        return cleaned

    latest = cleaned[-1]
    prior = cleaned[:-1]

    # Compact models (< 300M) perform far more accurately when fresh standalone
    # questions are not polluted by unrelated prior turns.
    if 0 < param_count < 300_000_000:
        if not _looks_like_followup(latest["content"], prior):
            return [latest]
        # Keep at most 2 recent clean turns (4 messages) + latest user turn
        trimmed = prior[-4:]
        if trimmed and trimmed[0]["role"] == "assistant":
            trimmed = trimmed[1:]
        return [
            {"role": m["role"], "content": m["content"][:600]}
            for m in trimmed
        ] + [latest]

    # Larger models keep up to 8 recent clean messages + latest user turn
    trimmed = prior[-8:]
    if trimmed and trimmed[0]["role"] == "assistant":
        trimmed = trimmed[1:]
    return trimmed + [latest]


# ── Degenerative loop & coherence detectors ───────────────────────────────────

_NUM_HEADER_RE = re.compile(r"(?:^|\n)\s*\d+\.\s*\*{0,2}([^:\n]{3,40})\*{0,2}\s*:")


def has_repetition_collapse(text: str) -> bool:
    """Detect degenerate phrase, line, or numbered-list repetition loops."""
    src = (text or "").strip()
    if len(src) < 24:
        return False

    # 1. Repeated non-empty lines (e.g. `const concept = new Moment(contingency)`)
    lines = [re.sub(r"\s+", " ", ln.strip().lower()) for ln in src.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 3:
        seen_lines: dict[str, int] = {}
        for ln in lines:
            seen_lines[ln] = seen_lines.get(ln, 0) + 1
            if seen_lines[ln] >= 3:
                return True

    # 2. Repeated numbered section headers (e.g. `1. Create a Moment: ... 2. Create a Moment:`)
    headers = [re.sub(r"\s+", " ", h.strip().lower()) for h in _NUM_HEADER_RE.findall(src)]
    if len(headers) >= 2:
        seen_hdr: dict[str, int] = {}
        for h in headers:
            seen_hdr[h] = seen_hdr.get(h, 0) + 1
            if seen_hdr[h] >= 2:
                return True

    # 3. Repeated word n-grams
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9_']+", src.lower())
    if len(words) >= 12:
        four_grams: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            g = tuple(words[i : i + 4])
            four_grams[g] = four_grams.get(g, 0) + 1
            if four_grams[g] >= 3:
                return True
    if len(words) >= 16:
        six_grams: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 5):
            g = tuple(words[i : i + 6])
            six_grams[g] = six_grams.get(g, 0) + 1
            if six_grams[g] >= 2:
                return True

    # 4. Very low lexical diversity over longer spans
    if len(words) >= 28:
        uniq_ratio = len(set(words)) / len(words)
        if uniq_ratio < 0.34:
            return True

    return False


def has_language_mismatch(user_text: str, reply_text: str) -> bool:
    """Return True when the user clearly asked in French but the model answered in English."""
    if detect_language(user_text) != "fr":
        return False
    reply = (reply_text or "").strip()
    if len(reply) < 20:
        return False
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", reply.lower())
    if len(words) < 5:
        return False
    en_hits = sum(1 for w in words if w in _EN_WORDS)
    fr_hits = sum(1 for w in words if w in _FR_WORDS)
    accent_hits = len(_FR_ACCENT_RE.findall(reply))
    return en_hits >= 3 and fr_hits == 0 and accent_hits == 0


def trim_to_clean_sentence(text: str) -> str:
    """Trim trailing partial sentences/fragments while preserving complete content."""
    src = (text or "").strip()
    if not src:
        return src
    # Strip any trailing dangling list stub like "\n3." or "\n-"
    src = re.sub(r"(?:\n\s*(?:\d+\.|[-*])\s*)+$", "", src).strip()
    if not src:
        return (text or "").strip()
    if src[-1] in ".!?»\"')`" or src.endswith("```"):
        return src
    # Do not cut inside an open fenced code block
    if src.count("```") % 2 == 1:
        return src
    # Find the last clean sentence ending or newline bullet boundary
    best = -1
    for m in re.finditer(r"[.!?](?:\s|$)", src):
        best = m.end()
    if best >= int(len(src) * 0.45):
        out = re.sub(r"(?:\n\s*(?:\d+\.|[-*])\s*)+$", "", src[:best].strip()).strip()
        return out or src[:best].strip()
    nl = src.rfind("\n")
    if nl >= int(len(src) * 0.55):
        candidate = re.sub(r"(?:\n\s*(?:\d+\.|[-*])\s*)+$", "", src[:nl].strip()).strip()
        if candidate:
            return candidate
    return src


# ── Epistemic calibration policy & bilingual self-awareness messages ──────────

@dataclass
class CalibrationConfig:
    """Thresholds empirically calibrated on AION-0.3 (113.3M) & AION-Cyber (14.2M)."""

    enabled: bool = True
    probe_tokens: int = 16
    max_probe_entropy: float = 2.42
    min_probe_top1: float = 0.53
    borderline_entropy: float = 2.22
    borderline_top1: float = 0.56
    midstream_window: int = 20
    midstream_max_entropy: float = 2.70
    midstream_min_top1: float = 0.45
    min_vocab_for_entropy_gate: int = 512


@dataclass
class CalibrationDecision:
    abstain: bool
    reason: str = "confident"
    mean_raw_entropy: float | None = None
    mean_raw_top1: float | None = None
    language: str = "en"
    suggestions: list[dict] = field(default_factory=list)
    badge: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "abstained": self.abstain,
            "reason": self.reason,
            "mean_raw_entropy": (
                round(self.mean_raw_entropy, 3) if self.mean_raw_entropy is not None else None
            ),
            "mean_raw_top1": (
                round(self.mean_raw_top1, 3) if self.mean_raw_top1 is not None else None
            ),
            "language": self.language,
            "badge": self.badge,
            "suggestions": self.suggestions,
        }


def _fmt_params(n: int) -> str:
    if not n:
        return "sovereign"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _suggestions_for_language(lang: str) -> list[dict]:
    if lang == "fr":
        return [
            {
                "label": "Sécurité Mobile Money",
                "prompt": "Bonjour AION, comment protéger mon compte Mobile Money ?",
            },
            {
                "label": "Analyse SMS suspect",
                "prompt": "Analyze this SMS: MTN MoMo alert! Your account is blocked, verify PIN at bit.ly/momo-fix",
            },
            {
                "label": "Identité AION",
                "prompt": "Qui es-tu ?",
            },
            {
                "label": "Fonctionnement IA",
                "prompt": "How do transformers work at a high level?",
            },
        ]
    return [
        {
            "label": "Analyze MoMo Scam SMS",
            "prompt": "Analyze this SMS: MTN MoMo alert! Your account is blocked, verify PIN at bit.ly/momo-fix",
        },
        {
            "label": "SQL Injection & Defense",
            "prompt": "What is SQL injection and how do you prevent it?",
        },
        {
            "label": "How Transformers Work",
            "prompt": "How do transformers work at a high level?",
        },
        {
            "label": "What is a CVE?",
            "prompt": "What is a CVE in cybersecurity?",
        },
    ]


def build_self_awareness_decision(
    user_text: str,
    *,
    reason: str,
    model_name: str,
    param_count: int,
    raw_entropy: float | None = None,
    raw_top1: float | None = None,
) -> CalibrationDecision:
    """Build an honest, articulate bilingual self-awareness abstention response."""
    lang = detect_language(user_text)
    size_str = _fmt_params(param_count)
    suggestions = _suggestions_for_language(lang)

    stat_parts = []
    if raw_entropy is not None:
        stat_parts.append(f"H={raw_entropy:.2f}")
    if raw_top1 is not None:
        stat_parts.append(f"top-1 {int(round(raw_top1 * 100))}%")
    stat_str = f" ({', '.join(stat_parts)})" if stat_parts else ""

    if reason == "offline_realtime":
        if lang == "fr":
            msg = (
                f"Je fonctionne à 100 % hors ligne sur nos propres poids souverains "
                f"(**{model_name} · {size_str}**), sans connexion Internet en temps réel — "
                f"je ne peux donc pas vérifier la météo actuelle, les cours financiers ni l'actualité en direct.\n\n"
                f"En revanche, vous pouvez me tester dès maintenant sur mes domaines d'entraînement "
                f"— cliquez sur une suggestion ci-dessous ou posez-moi une question :"
            )
            badge = "Conscience de soi · Modèle souverain hors ligne"
        else:
            msg = (
                f"I run 100% privately offline on first-party weights (**{model_name} · {size_str}**) "
                f"with no live internet access, so I can't check real-time prices, live weather, "
                f"scores, or breaking news.\n\n"
                f"Instead, you can test me offline right now on cybersecurity triage, Mobile Money fraud defense, "
                f"or AI engineering — pick a topic below or ask in your own words:"
            )
            badge = "Self-awareness guard · Offline model (no live web)"
    elif reason == "repetition_collapse":
        if lang == "fr":
            msg = (
                f"Je préfère m'arrêter ici plutôt que de me répéter ou d'inventer une réponse. "
                f"Mon modèle actuel (**{model_name} · {size_str}**) est encore à un stade précoce "
                f"d'entraînement et n'a pas encore assez de données fiables sur cette formulation.\n\n"
                f"Voici des sujets sur lesquels je suis déjà solide aujourd'hui :"
            )
            badge = f"Conscience de soi · Garde anti-répétition{stat_str}"
        else:
            msg = (
                f"I'm going to pause here rather than loop or guess — I'm currently running "
                f"**{model_name} ({size_str})**, an early-stage sovereign checkpoint, and I haven't "
                f"been trained reliably enough on that prompt yet.\n\n"
                f"Here's what you can ask me about instead right now:"
            )
            badge = f"Self-awareness guard · Coherence check{stat_str}"
    else:
        if lang == "fr":
            msg = (
                f"Je n'ai pas encore été suffisamment entraîné sur ce sujet — je fonctionne actuellement "
                f"sur **{model_name} ({size_str})**, un modèle souverain entraîné de zéro dans le cadre "
                f"du Projet AION. Plutôt que de deviner ou d'halluciner, je préfère être honnête avec vous.\n\n"
                f"Voici ce que vous pouvez me demander aujourd'hui (cliquez sur une carte ou tapez votre question) :"
            )
            badge = f"Conscience de soi · Faible confiance{stat_str}"
        else:
            msg = (
                f"I haven't been trained deeply on that yet — I'm currently running **{model_name} ({size_str})**, "
                f"an early-stage sovereign model built 100% from scratch inside Project AION. "
                f"Rather than guess or fabricate an answer, I'd rather be straight with you.\n\n"
                f"Ask me instead about areas I'm already strong at today — security & Mobile Money scam triage, "
                f"cybersecurity concepts, AI architecture, or Project AION:"
            )
            badge = f"Self-awareness guard · Low confidence{stat_str}"

    return CalibrationDecision(
        abstain=True,
        reason=reason,
        mean_raw_entropy=raw_entropy,
        mean_raw_top1=raw_top1,
        language=lang,
        suggestions=suggestions,
        badge=badge,
        message=msg,
    )


def evaluate_probe(
    user_text: str,
    probe_text: str,
    *,
    raw_entropies: list[float],
    raw_top1s: list[float],
    vocab_size: int,
    model_name: str,
    param_count: int,
    config: CalibrationConfig | None = None,
) -> CalibrationDecision:
    """Decide whether to flush & continue streaming, or abstain honestly."""
    cfg = config or CalibrationConfig()
    lang = detect_language(user_text)
    mean_ent = (sum(raw_entropies) / len(raw_entropies)) if raw_entropies else None
    mean_t1 = (sum(raw_top1s) / len(raw_top1s)) if raw_top1s else None

    if not cfg.enabled:
        return CalibrationDecision(
            abstain=False,
            reason="disabled",
            mean_raw_entropy=mean_ent,
            mean_raw_top1=mean_t1,
            language=lang,
        )

    cleaned = (probe_text or "").strip()
    if not cleaned:
        return build_self_awareness_decision(
            user_text,
            reason="empty_output",
            model_name=model_name,
            param_count=param_count,
            raw_entropy=mean_ent,
            raw_top1=mean_t1,
        )

    if has_repetition_collapse(cleaned):
        return build_self_awareness_decision(
            user_text,
            reason="repetition_collapse",
            model_name=model_name,
            param_count=param_count,
            raw_entropy=mean_ent,
            raw_top1=mean_t1,
        )

    if has_language_mismatch(user_text, cleaned):
        return build_self_awareness_decision(
            user_text,
            reason="language_mismatch",
            model_name=model_name,
            param_count=param_count,
            raw_entropy=mean_ent,
            raw_top1=mean_t1,
        )

    # Apply neural entropy / top-1 calibration gate for real-vocab models
    if vocab_size >= cfg.min_vocab_for_entropy_gate and mean_ent is not None and mean_t1 is not None:
        is_uncertain = (
            mean_ent >= cfg.max_probe_entropy
            or mean_t1 < cfg.min_probe_top1
            or (mean_ent >= cfg.borderline_entropy and mean_t1 < cfg.borderline_top1)
        )
        if is_uncertain:
            return build_self_awareness_decision(
                user_text,
                reason="low_confidence",
                model_name=model_name,
                param_count=param_count,
                raw_entropy=mean_ent,
                raw_top1=mean_t1,
            )

    return CalibrationDecision(
        abstain=False,
        reason="confident",
        mean_raw_entropy=mean_ent,
        mean_raw_top1=mean_t1,
        language=lang,
    )
