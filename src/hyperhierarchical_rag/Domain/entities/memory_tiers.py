"""Domain entities for the 4-Tier Cognitive Memory and Retrieval-First RAG architecture.

Tiers:
- L0 Episodic Memory: Raw chunked documents/episodes with temporal validity and access decay.
- L1 Semantic Hypergraph Memory: Dual-level (LOCAL/GLOBAL) entities and n-ary hyperedges.
- L2 Working & Consolidated Memory: Session-scoped working memories with consolidation & pruning.
- L3 Parametric Calibration Layer: Low-rank geometry calibration metadata (GeoEmerge-RAG).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

MemoryTier = Literal["working", "consolidated"]


@dataclass
class EpisodicChunk:
    """L0 episodic chunk with provenance, character spans, bi-temporal window, and decay."""

    chunk_id: str
    doc_id: str
    content: str
    start_char: int = 0
    end_char: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    valid_from: str | None = None
    valid_until: str | None = None
    access_count: int = 0
    salience: float = 1.0
    encoder_fingerprint: str | None = None
    created_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "metadata": self.metadata,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "access_count": self.access_count,
            "salience": self.salience,
            "encoder_fingerprint": self.encoder_fingerprint,
            "created_at": self.created_at,
        }


@dataclass
class TieredMemoryPoint:
    """L2 working/consolidated n-ary memory point with session scope and temporal conflict links."""

    id: int
    involved_objects: list[str]
    description: str
    source_query: str | None = None
    session_id: str = "default"
    tier: MemoryTier = "working"
    confidence: float = 1.0
    access_count: int = 1
    valid_from: str | None = None
    valid_until: str | None = None
    superseded_by: int | None = None
    created_at: str | None = None
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "involved_objects": self.involved_objects,
            "description": self.description,
            "source_query": self.source_query,
            "session_id": self.session_id,
            "tier": self.tier,
            "confidence": self.confidence,
            "access_count": self.access_count,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "superseded_by": self.superseded_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class EvidenceItem:
    """Single ranked evidence chunk returned in Retrieval-First recall bundles."""

    chunk_id: str
    doc_id: str
    content: str
    score: float
    score_breakdown: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    valid_from: str | None = None
    valid_until: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "score": self.score,
            "score_breakdown": self.score_breakdown,
            "metadata": self.metadata,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
        }


@dataclass
class HypergraphPath:
    """A concrete multi-hop traversal path across L1 n-ary hyperedges."""

    seed_entity: str
    target_entity: str
    hops: int
    ppr_score: float
    via_relations: list[str] = field(default_factory=list)
    path_nodes: list[str] = field(default_factory=list)
    level: str = "local"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_entity": self.seed_entity,
            "target_entity": self.target_entity,
            "hops": self.hops,
            "ppr_score": self.ppr_score,
            "via_relations": self.via_relations,
            "path_nodes": self.path_nodes,
            "level": self.level,
        }


@dataclass
class DynamicHopReport:
    """Auditable trace of complexity-driven dynamic multi-hop hypergraph expansion."""

    policy: Literal["adaptive", "fixed"]
    hops_executed: int
    safety_max_hops: int
    stop_reason: str
    initial_entropy: float = 1.0
    top1_margin: float = 0.0
    final_ppr_entropy: float = 1.0
    bridges_connected: int = 0
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "hops_executed": self.hops_executed,
            "safety_max_hops": self.safety_max_hops,
            "stop_reason": self.stop_reason,
            "initial_entropy": round(self.initial_entropy, 4),
            "top1_margin": round(self.top1_margin, 4),
            "final_ppr_entropy": round(self.final_ppr_entropy, 4),
            "bridges_connected": self.bridges_connected,
            "steps": self.steps,
        }


@dataclass
class RecallResult:
    """Retrieval-First evidence bundle for host AI agents (with optional synthesis)."""

    query: str
    mode: str
    session_id: str
    evidence: list[EvidenceItem] = field(default_factory=list)
    hypergraph_paths: list[HypergraphPath] = field(default_factory=list)
    working_memory: list[dict[str, Any]] = field(default_factory=list)
    calibration: dict[str, Any] = field(default_factory=dict)
    hop_trace: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "session_id": self.session_id,
            "evidence": [item.to_dict() for item in self.evidence],
            "hypergraph_paths": [path.to_dict() for path in self.hypergraph_paths],
            "working_memory": self.working_memory,
            "calibration": self.calibration,
            "hop_trace": self.hop_trace,
            "answer": self.answer,
            "stats": self.stats,
        }


@dataclass
class ConsolidationReport:
    """Outcome summary of an L2 -> L1 memory consolidation pass."""

    session_id: str | None
    scanned: int
    merged_duplicates: int
    superseded_conflicts: int
    decayed: int
    pruned: int
    promoted_to_l1: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "scanned": self.scanned,
            "merged_duplicates": self.merged_duplicates,
            "superseded_conflicts": self.superseded_conflicts,
            "decayed": self.decayed,
            "pruned": self.pruned,
            "promoted_to_l1": self.promoted_to_l1,
        }
