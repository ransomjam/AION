"""ProjectRetriever — zero-dependency BM25 RAG over AION project datasets.

Grounds chat responses in the active project's own documents (such as
``aion-cyber`` CVEs, MITRE ATT&CK, OWASP guides, or custom notes) without any
external vector database.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from aion.chat.knowledge import SovereignKnowledgeBase, normalize_for_retrieval
from aion.datasets.store import DatasetStore

_WORD_RE = re.compile(r"[a-z0-9_.\-]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "could", "should", "would", "will", "about", "into",
    "your", "you", "our", "their", "they", "them", "been", "being", "also",
    "les", "des", "une", "que", "qui", "dans", "pour", "par", "sur", "avec",
})


def _terms(text: str) -> list[str]:
    norm = normalize_for_retrieval(text)
    return [w for w in _WORD_RE.findall(norm) if w not in _STOPWORDS]


class ProjectRetriever:
    """BM25 lexical retriever across a project's ``DatasetStore``."""

    def __init__(self, data_dir: Path) -> None:
        self.store = DatasetStore(Path(data_dir))

    def search(
        self,
        query: str,
        *,
        dataset_ids: list[str] | None = None,
        top_k: int = 3,
        max_excerpt_chars: int = 420,
        max_docs_per_dataset: int = 500,
        include_sovereign_kb: bool = False,
        kb_min_score: float = 2.0,
    ) -> list[dict]:
        """Return up to ``top_k`` BM25-ranked excerpts matching ``query``."""
        q_terms = _terms(query)
        if not q_terms:
            return []
        q_set = set(q_terms)

        datasets = self.store.list()
        if dataset_ids:
            allowed = set(dataset_ids)
            datasets = [d for d in datasets if d.id in allowed]

        # Collect candidate docs that share at least one query term
        docs: list[tuple[str, int, str, Counter, int]] = []
        df: Counter = Counter()
        total_len = 0
        total_docs = 0

        for ds in datasets:
            for count, (doc_id, text) in enumerate(ds.stream()):
                if count >= max_docs_per_dataset:
                    break
                toks = _terms(text[:4000])
                if not toks:
                    continue
                total_docs += 1
                total_len += len(toks)
                tf = Counter(toks)
                overlap = q_set.intersection(tf.keys())
                if overlap:
                    for t in overlap:
                        df[t] += 1
                    docs.append((ds.id, doc_id, text, tf, len(toks)))

        results: list[dict] = []
        if docs and total_docs > 0:
            avgdl = max(1.0, total_len / total_docs)
            k1, b = 1.5, 0.75
            scored: list[tuple[float, str, int, str]] = []

            for ds_id, doc_id, text, tf, dl in docs:
                score = 0.0
                for t in q_terms:
                    f = tf.get(t, 0)
                    if f == 0:
                        continue
                    idf = math.log(1.0 + (total_docs - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
                if score > 0:
                    scored.append((score, ds_id, doc_id, text))

            scored.sort(key=lambda item: item[0], reverse=True)
            for score, ds_id, doc_id, text in scored[:top_k]:
                excerpt = _best_excerpt(text, q_terms, max_chars=max_excerpt_chars)
                results.append({
                    "dataset_id": ds_id,
                    "doc_id": doc_id,
                    "score": round(score, 4),
                    "excerpt": excerpt,
                })

        if include_sovereign_kb:
            kb_hits = SovereignKnowledgeBase().search(query, top_k=top_k, min_score=kb_min_score)
            results.extend(kb_hits)
            results.sort(key=lambda h: float(h.get("score", 0.0)), reverse=True)
            results = results[:top_k]

        return results

    @staticmethod
    def format_context(hits: list[dict]) -> str:
        """Render retrieved hits as a compact context block for the system prompt."""
        if not hits:
            return ""
        lines = ["Retrieved project knowledge (use when relevant and cite source):"]
        for i, h in enumerate(hits, 1):
            lines.append(f"[{i}] ({h['dataset_id']}#{h['doc_id']}) {h['excerpt']}")
        return "\n".join(lines)


def _best_excerpt(text: str, q_terms: list[str], *, max_chars: int = 420) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    low = clean.lower()
    pos = -1
    for t in q_terms:
        idx = low.find(t)
        if idx != -1:
            pos = idx
            break
    if pos == -1:
        return clean[:max_chars].rstrip() + "…"
    start = max(0, pos - max_chars // 4)
    end = min(len(clean), start + max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return prefix + clean[start:end].strip() + suffix
