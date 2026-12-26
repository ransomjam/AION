"""Safe local ToolRegistry for AION interactive chat.

Gives AION models deterministic, sandboxed tools they can invoke via
``<|tool|>{"name": "...", "arguments": {...}}<|/tool|>``:
- ``calculator``: safe AST-based math evaluator (no ``eval``)
- ``search_project``: BM25 retrieval over the active project's datasets
- ``analyze_indicators``: deterministic URL, phone, shortener, and social-engineering
  indicator extraction for cybersecurity triage
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass
from typing import Callable

from .rag import ProjectRetriever

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_URL_RE = re.compile(r"https?://[^\s]+|\b(?:bit\.ly|tinyurl\.com|cutt\.ly|t\.co)/[^\s]+", re.I)
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?(?:\d[\s\-]?){8,12}")
_URGENCY_RE = re.compile(
    r"\b(urgent|immediately|blocked|suspended|verify now|expire|account locked|"
    r"bloqué|suspendu|immédiatement|vérifier|code pin|otp|mot de passe|password|pin)\b",
    re.I,
)
_SHORTENERS = ("bit.ly", "tinyurl.com", "cutt.ly", "t.co", "rb.gy")


def safe_calculate(expression: str) -> dict:
    """Safely evaluate a basic arithmetic expression using Python's AST."""
    if not isinstance(expression, str) or len(expression) > 200:
        return {"error": "expression must be a short string"}
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        return {"error": f"invalid syntax: {exc.msg}"}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    try:
        val = _eval(tree)
        return {"expression": expression.strip(), "result": val}
    except Exception as exc:
        return {"error": str(exc)}


def analyze_indicators(text: str) -> dict:
    """Extract deterministic security/phishing indicators from a message."""
    urls = _URL_RE.findall(text or "")
    short_links = [u for u in urls if any(s in u.lower() for s in _SHORTENERS)]
    phones = [p.strip() for p in _PHONE_RE.findall(text or "") if sum(c.isdigit() for c in p) >= 8]
    urgency_hits = sorted({m.group(0).lower() for m in _URGENCY_RE.finditer(text or "")})

    score = 0
    if short_links:
        score += 3
    elif urls:
        score += 1
    if urgency_hits:
        score += min(3, len(urgency_hits))
    if any(w in urgency_hits for w in ("pin", "otp", "password", "code pin", "mot de passe")):
        score += 3

    risk = "High" if score >= 5 else ("Medium" if score >= 2 else "Low")
    return {
        "urls": urls,
        "shortened_links": short_links,
        "phone_numbers": phones,
        "social_engineering_terms": urgency_hits,
        "heuristic_risk": risk,
    }


@dataclass
class ToolDef:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict], dict]


class ToolRegistry:
    """Registry of safe local tools callable during chat."""

    def __init__(self, retriever: ProjectRetriever | None = None) -> None:
        self._tools: dict[str, ToolDef] = {}
        self.register(ToolDef(
            name="calculator",
            description="Evaluate an arithmetic expression.",
            parameters={"expression": "string"},
            handler=lambda args: safe_calculate(str(args.get("expression", ""))),
        ))
        self.register(ToolDef(
            name="analyze_indicators",
            description="Extract URLs, short links, phone numbers, and phishing indicators from text.",
            parameters={"text": "string"},
            handler=lambda args: analyze_indicators(str(args.get("text", ""))),
        ))
        if retriever is not None:
            self.register(ToolDef(
                name="search_project",
                description="Search documents in the current AION project datasets.",
                parameters={"query": "string", "top_k": "int (optional)"},
                handler=lambda args: {
                    "hits": retriever.search(
                        str(args.get("query", "")),
                        top_k=int(args.get("top_k", 3)),
                    )
                },
            ))

    def register(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]

    def system_spec(self) -> str:
        lines = [
            "Available tools (invoke with <|tool|>{\"name\": \"...\", \"arguments\": {...}}<|/tool|>):"
        ]
        for t in self._tools.values():
            lines.append(f"- {t.name}({json.dumps(t.parameters)}): {t.description}")
        return "\n".join(lines)

    def execute(self, name: str, arguments: dict | None = None) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return tool.handler(arguments or {})
        except Exception as exc:
            return {"error": str(exc)}
