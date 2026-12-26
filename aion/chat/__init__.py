"""aion.chat — multi-turn conversation templates, persistence, RAG, and tools."""

from .rag import ProjectRetriever
from .sessions import ConversationStore, SessionNotFound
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
    "ChatMessage", "ChatTemplate", "DEFAULT_SYSTEM_PROMPT",
    "SYS_TOK", "USER_TOK", "ASST_TOK", "EOT_TOK",
    "THINK_START", "THINK_END", "TOOL_START", "TOOL_END",
    "TOOL_RES_START", "TOOL_RES_END",
    "ConversationStore", "SessionNotFound",
    "ProjectRetriever",
    "ToolDef", "ToolRegistry", "safe_calculate", "analyze_indicators",
]
