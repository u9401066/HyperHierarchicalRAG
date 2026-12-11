"""Deterministic chunking & dual-level (LOCAL/GLOBAL) n-ary hypergraph extraction.

Works completely offline with zero LLM calls via ``HeuristicHypergraphExtractor``,
while optionally accepting an async LLM callable for enriched entity/hyperedge extraction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from hyperhierarchical_rag.Domain.entities import HyperEdge, HyperNode, NodeLevel
from hyperhierarchical_rag.Infrastructure.persistence.sqlite_repository import tokenize_bilingual

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_CAP_PHRASE_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9\-]*(?:\s+(?:[A-Z][A-Za-z0-9\-]*|[0-9]+(?:\.[0-9]+)?)){0,3}\b"
)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9\-_]{1,10}\b")
_CODE_TERM_RE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
_CJK_PHRASE_RE = re.compile(r"[\u4e00-\u9fff]{2,8}")
_HEADING_RE = re.compile(r"^#{1,4}\s+(.+)$", re.MULTILINE)

_STOPWORDS = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "with",
        "from",
        "into",
        "over",
        "under",
        "after",
        "before",
        "between",
        "however",
        "therefore",
        "because",
        "while",
        "where",
        "when",
        "which",
        "what",
        "there",
        "their",
        "they",
        "also",
        "such",
        "more",
        "most",
        "some",
        "many",
        "each",
        "both",
        "using",
        "used",
        "uses",
        "note",
        "summary",
        "section",
        "introduction",
        "conclusion",
        "我們",
        "他們",
        "這個",
        "那個",
        "可以",
        "以及",
        "因為",
        "所以",
        "如果",
        "但是",
        "需要",
        "透過",
        "進行",
        "一個",
        "使用",
    }
)


@dataclass
class TextChunkSpan:
    """Deterministic text chunk with exact character offset spans."""

    chunk_id: str
    doc_id: str
    content: str
    start_char: int
    end_char: int


@dataclass
class ExtractionOutput:
    """Extracted L1 dual-level nodes and n-ary hyperedges for a chunk or document."""

    nodes: list[HyperNode] = field(default_factory=list)
    edges: list[HyperEdge] = field(default_factory=list)


def chunk_text_deterministic(
    text: str,
    doc_id: str,
    *,
    max_chars: int = 800,
    overlap_chars: int = 80,
) -> list[TextChunkSpan]:
    """Split text into deterministic paragraph/sentence-aware chunks with exact spans."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        cid = f"{doc_id}:c0:{hashlib.sha256(cleaned.encode('utf-8')).hexdigest()[:8]}"
        return [TextChunkSpan(cid, doc_id, cleaned, 0, len(cleaned))]

    chunks: list[TextChunkSpan] = []
    start = 0
    idx = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # Prefer paragraph or sentence boundary near the end of the window
            window = cleaned[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("。"),
                window.rfind("! "),
                window.rfind("? "),
                window.rfind("！"),
                window.rfind("？"),
                window.rfind("\n"),
            )
            if split_pos > max_chars // 3:
                end = start + split_pos + 1
        piece = cleaned[start:end].strip()
        if piece:
            cid = f"{doc_id}:c{idx}:{hashlib.sha256(piece.encode('utf-8')).hexdigest()[:8]}"
            chunks.append(TextChunkSpan(cid, doc_id, piece, start, end))
            idx += 1
        if end >= n:
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


class HeuristicHypergraphExtractor:
    """Fast, deterministic bilingual extractor building LOCAL/GLOBAL nodes and n-ary hyperedges."""

    def extract_chunk(
        self,
        chunk: TextChunkSpan,
        *,
        global_themes: list[str] | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> ExtractionOutput:
        nodes_by_id: dict[str, HyperNode] = {}
        edges: list[HyperEdge] = []

        # 1. Extract GLOBAL theme nodes from headings or document-level themes
        theme_ids: list[str] = []
        raw_themes = list(global_themes or [])
        for match in _HEADING_RE.findall(chunk.content):
            title = match.strip()
            if 2 <= len(title) <= 60:
                raw_themes.append(title)

        for theme in raw_themes[:4]:
            node = HyperNode(
                name=theme,
                description=f"Global theme in document {chunk.doc_id}",
                level=NodeLevel.GLOBAL,
                keywords=list(dict.fromkeys(tokenize_bilingual(theme))),
                source_id=chunk.chunk_id,
                valid_from=valid_from,
                valid_until=valid_until,
            )
            nodes_by_id[node.id] = node
            theme_ids.append(node.id)

        # 2. Extract LOCAL entities per sentence and link co-occurring entities with n-ary hyperedges
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk.content) if s.strip()]
        chunk_local_ids: list[str] = []

        for sent_idx, sentence in enumerate(sentences):
            entities = self._extract_sentence_entities(sentence)
            sent_node_ids: list[str] = []
            for ent in entities[:8]:
                node = HyperNode(
                    name=ent,
                    description=sentence[:220],
                    level=NodeLevel.LOCAL,
                    keywords=list(dict.fromkeys([ent.lower(), *tokenize_bilingual(ent)])),
                    source_id=chunk.chunk_id,
                    valid_from=valid_from,
                    valid_until=valid_until,
                )
                if node.id not in nodes_by_id:
                    nodes_by_id[node.id] = node
                if node.id not in sent_node_ids:
                    sent_node_ids.append(node.id)
                if node.id not in chunk_local_ids:
                    chunk_local_ids.append(node.id)

            # Build an n-ary hyperedge linking all entities co-occurring in this sentence
            if len(sent_node_ids) >= 2:
                edge_hash = hashlib.sha256(
                    f"{chunk.chunk_id}:s{sent_idx}:{','.join(sorted(sent_node_ids))}".encode()
                ).hexdigest()[:16]
                edges.append(
                    HyperEdge(
                        id=f"he_{edge_hash}",
                        node_ids=set(sent_node_ids),
                        relation=self._infer_relation(sentence),
                        weight=min(1.0, 0.55 + 0.1 * len(sent_node_ids)),
                        context=sentence[:300],
                        source_id=chunk.chunk_id,
                        valid_from=valid_from,
                        valid_until=valid_until,
                    )
                )

        # 3. Cross-level hierarchical hyperedges linking GLOBAL themes <-> LOCAL entities
        if theme_ids and chunk_local_ids:
            for tid in theme_ids:
                members = {tid, *chunk_local_ids[:8]}
                if len(members) >= 2:
                    edge_hash = hashlib.sha256(
                        f"{chunk.chunk_id}:global:{','.join(sorted(members))}".encode()
                    ).hexdigest()[:16]
                    edges.append(
                        HyperEdge(
                            id=f"hg_{edge_hash}",
                            node_ids=members,
                            relation="belongs_to_theme",
                            weight=0.75,
                            context=chunk.content[:240],
                            source_id=chunk.chunk_id,
                            valid_from=valid_from,
                            valid_until=valid_until,
                        )
                    )

        return ExtractionOutput(nodes=list(nodes_by_id.values()), edges=edges)

    def extract_document_themes(self, text: str, max_themes: int = 3) -> list[str]:
        """Identify top document-level GLOBAL theme labels."""
        headings = [h.strip() for h in _HEADING_RE.findall(text) if 2 <= len(h.strip()) <= 60]
        if headings:
            return list(dict.fromkeys(headings))[:max_themes]
        counts: Counter[str] = Counter()
        for ent in self._extract_sentence_entities(text):
            if len(ent) >= 3:
                counts[ent] += 1
        return [term for term, _ in counts.most_common(max_themes)]

    def _extract_sentence_entities(self, sentence: str) -> list[str]:
        candidates: list[str] = []
        for pattern in (_ACRONYM_RE, _CAP_PHRASE_RE, _CODE_TERM_RE):
            for m in pattern.findall(sentence):
                cleaned = m.strip(" -_.,;:()[]{}\"'")
                if len(cleaned) >= 2 and cleaned.lower() not in _STOPWORDS:
                    candidates.append(cleaned)
        # Extract CJK terms (2-6 char phrases, splitting on common Chinese function words)
        for span in _CJK_PHRASE_RE.findall(sentence):
            parts = re.split(r"[的是在和與及對把被由為於將從到以或並而但因所就也都又還]", span)
            for part in parts:
                p = part.strip()
                if 2 <= len(p) <= 6 and p not in _STOPWORDS:
                    candidates.append(p)
        # Deduplicate preserving order (case-insensitive)
        seen: set[str] = set()
        unique: list[str] = []
        for item in candidates:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                unique.append(item)
        return unique

    def _infer_relation(self, sentence: str) -> str:
        low = sentence.lower()
        if any(w in low for w in ("treat", "inhibits", "reduces", "improves", "治療", "抑制", "降低")):
            return "affects"
        if any(w in low for w in ("uses", "integrates", "combines", "built on", "整合", "結合", "使用")):
            return "integrates"
        if any(w in low for w in ("causes", "leads to", "results in", "導致", "引起")):
            return "causes"
        if any(w in low for w in ("part of", "contains", "belongs", "包含", "屬於")):
            return "contains"
        return "co_occurs_in_context"


class LLMHypergraphExtractor:
    """Optional LLM-augmented extractor that falls back safely to HeuristicHypergraphExtractor."""

    def __init__(
        self,
        llm_func: Callable[[str, str], Awaitable[str]] | None = None,
    ) -> None:
        self._llm_func = llm_func
        self._heuristic = HeuristicHypergraphExtractor()

    async def extract_chunk(
        self,
        chunk: TextChunkSpan,
        *,
        global_themes: list[str] | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> ExtractionOutput:
        base = self._heuristic.extract_chunk(
            chunk,
            global_themes=global_themes,
            valid_from=valid_from,
            valid_until=valid_until,
        )
        if self._llm_func is None:
            return base

        system_prompt = (
            "Extract entities (level: local or global) and n-ary hyperedges as strict JSON: "
            '{"entities":[{"name":"...","level":"local","description":"..."}],'
            '"hyperedges":[{"entities":["A","B","C"],"relation":"...","context":"..."}]}'
        )
        try:
            raw = await self._llm_func(chunk.content[:2000], system_prompt)
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end <= start:
                return base
            data: dict[str, Any] = json.loads(raw[start : end + 1])
            nodes_by_id = {n.id: n for n in base.nodes}
            for ent in data.get("entities", []):
                name = str(ent.get("name", "")).strip()
                if not name:
                    continue
                lvl = NodeLevel.GLOBAL if str(ent.get("level", "")).lower() == "global" else NodeLevel.LOCAL
                node = HyperNode(
                    name=name,
                    description=str(ent.get("description", ""))[:240],
                    level=lvl,
                    keywords=list(dict.fromkeys([name.lower(), *tokenize_bilingual(name)])),
                    source_id=chunk.chunk_id,
                    valid_from=valid_from,
                    valid_until=valid_until,
                )
                nodes_by_id[node.id] = node

            edges = list(base.edges)
            for he in data.get("hyperedges", []):
                names = [str(x).strip() for x in he.get("entities", []) if str(x).strip()]
                ids: set[str] = set()
                for name in names:
                    n = HyperNode(name=name, source_id=chunk.chunk_id)
                    if n.id not in nodes_by_id:
                        nodes_by_id[n.id] = n
                    ids.add(n.id)
                if len(ids) >= 2:
                    edges.append(
                        HyperEdge(
                            node_ids=ids,
                            relation=str(he.get("relation", "related_to"))[:80],
                            weight=0.9,
                            context=str(he.get("context", chunk.content[:220]))[:300],
                            source_id=chunk.chunk_id,
                            valid_from=valid_from,
                            valid_until=valid_until,
                        )
                    )
            return ExtractionOutput(nodes=list(nodes_by_id.values()), edges=edges)
        except Exception as exc:
            logger.debug("LLM extraction fell back to heuristic extractor: %s", exc)
            return base
