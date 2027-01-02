"""aion.chat — multi-turn conversation templates, persistence, RAG, and tools."""

from .calibration import (
    CalibrationConfig,
    CalibrationDecision,
    build_self_awareness_decision,
    detect_language,
    evaluate_probe,
    has_language_mismatch,
    has_repetition_collapse,
    is_realtime_offline_query,
    select_clean_context,
    trim_to_clean_sentence,
)
from .knowledge import (
    KNOWLEDGE_CARDS,
    KnowledgeCard,
    SovereignKnowledgeBase,
    generate_paraphrase_sft,
    generate_rag_sft,
    generate_self_awareness_dpo,
    normalize_for_retrieval,
)
from .rag import ProjectRetriever
from .sessions import ConversationStore, SessionNotFound
from .telemetry import DiscussionRecorder, anonymize_client, classify_request_source
from .template import (
    ASST_TOK,
    ChatMessage,
    ChatTemplate,
    DEFAULT_SYSTEM_PROMPT,
    EOT_TOK,
    SYS_TOK,
    THINK_END,
    THINK_START,
    TOOL_END,
    TOOL_RES_END,
    TOOL_RES_START,
    TOOL_START,
    USER_TOK,
)
from .tools import ToolDef, ToolRegistry, analyze_indicators, safe_calculate

__all__ = [
    "CalibrationConfig", "CalibrationDecision",
    "build_self_awareness_decision", "detect_language", "evaluate_probe",
    "has_language_mismatch", "has_repetition_collapse",
    "is_realtime_offline_query", "select_clean_context", "trim_to_clean_sentence",
    "ChatMessage", "ChatTemplate", "DEFAULT_SYSTEM_PROMPT",
    "SYS_TOK", "USER_TOK", "ASST_TOK", "EOT_TOK",
    "THINK_START", "THINK_END", "TOOL_START", "TOOL_END",
    "TOOL_RES_START", "TOOL_RES_END",
    "ConversationStore", "SessionNotFound",
    "DiscussionRecorder", "anonymize_client", "classify_request_source",
    "ProjectRetriever",
    "KNOWLEDGE_CARDS", "KnowledgeCard", "SovereignKnowledgeBase",
    "generate_paraphrase_sft", "generate_rag_sft", "generate_self_awareness_dpo",
    "normalize_for_retrieval",
    "ToolDef", "ToolRegistry", "safe_calculate", "analyze_indicators",
]
