"""
HyperHierarchicalRAG (v2.0) - 4-Tier Cognitive Memory & Calibrated Hypergraph Agent Plugin.

Combines:
- L0 Episodic Memory (SQLite WAL + FTS5 BM25 + fingerprint-pinned dense vectors)
- L1 Semantic Hypergraph Memory (LOCAL/GLOBAL entities + n-ary hyperedges + multi-hop PPR)
- L2 Working & Consolidated Memory (session-scoped HGMem points + temporal consolidation)
- L3 Parametric Calibration (GeoEmerge-RAG nullspace/spectral low-rank rerank hooks)

Packaged as a Retrieval-First MCP Server, CLI, and Agent Skill plugin.
"""

__version__ = "2.1.0"
__author__ = "u9401066"

from hyperhierarchical_rag.config import HyperHierarchicalConfig, get_config
from hyperhierarchical_rag.Domain.entities import (
    ConsolidationReport,
    DynamicHopReport,
    EpisodicChunk,
    EvidenceItem,
    HyperEdge,
    HypergraphPath,
    HyperNode,
    NodeLevel,
    RecallResult,
    TieredMemoryPoint,
)
from hyperhierarchical_rag.engine import RAGEngine

__all__ = [
    "__version__",
    "RAGEngine",
    "HyperHierarchicalConfig",
    "get_config",
    "HyperNode",
    "HyperEdge",
    "NodeLevel",
    "EpisodicChunk",
    "TieredMemoryPoint",
    "EvidenceItem",
    "HypergraphPath",
    "DynamicHopReport",
    "RecallResult",
    "ConsolidationReport",
]
