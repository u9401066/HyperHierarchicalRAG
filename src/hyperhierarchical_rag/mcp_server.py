"""
HyperHierarchicalRAG v2.0 MCP Server (Retrieval-First 4-Tier Cognitive Memory Agent Plugin).

Exposes 10 high-signal, orthogonal tools + 3 MCP Resources over stdio or Streamable HTTP:
  1. ingest            - Index documents into L0 Episodic + L1 Dual-Level Hypergraph
  2. recall            - Retrieval-First 4-tier recall (L0 + L1 PPR + L2 + L3 Calibration)
  3. remember          - Record L2 session working memory with bi-temporal validity
  4. consolidate       - Merge/supersede/decay/prune L2 memories & promote to L1 hyperedges
  5. calibrate         - Fit/activate/rollback/inspect L3 GeoEmerge low-rank calibration
  6. forget            - Persistently delete documents, entities, or memories
  7. graph_ops         - Inspect/upsert/merge/export L1 hypergraph nodes & n-ary edges
  8. visualize         - Render live L1/L2 hypergraph as Mermaid, HTML, or JSON
  9. evaluate_headroom - Run GeoEmerge cluster-paired headroom or 4-arm ablation check
 10. health            - Check 4-tier memory stats, vector drift, and active L3 profiles
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

try:
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import Context, FastMCP  # type: ignore[attr-defined,import-not-found,no-redef]
from pydantic import Field

from hyperhierarchical_rag.engine import HopPolicy, QueryMode, RAGEngine
from hyperhierarchical_rag.Infrastructure.calibration import CalibrationScope, CalibrationStrategy

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    """Application lifespan context holding the active RAGEngine."""

    engine: RAGEngine


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    """Initialize the zero-config 4-tier RAGEngine on server startup."""
    del server
    logger.info("HyperHierarchicalRAG v2.0 MCP Server starting...")
    engine = RAGEngine.from_env()
    init_info = await engine.initialize()
    logger.info("RAGEngine v2.0 initialized: %s", init_info.get("db_path"))
    try:
        yield AppContext(engine=engine)
    finally:
        logger.info("HyperHierarchicalRAG v2.0 MCP Server stopped")


mcp = FastMCP("HyperHierarchicalRAG", lifespan=app_lifespan)


def _ok(data: Any) -> dict[str, Any]:
    if hasattr(data, "to_dict"):
        return {"status": "success", "data": data.to_dict()}
    return {"status": "success", "data": data}


def _err(exc: Exception | str) -> dict[str, Any]:
    return {"status": "error", "error": str(exc)}


def _get_engine(ctx: Context) -> RAGEngine:
    lifespan_ctx: Any = ctx.request_context.lifespan_context
    if isinstance(lifespan_ctx, AppContext):
        return lifespan_ctx.engine
    return lifespan_ctx["engine"]  # type: ignore[no-any-return]


# ==================== 10 Orthogonal Agent-First MCP Tools ====================


@mcp.tool(
    name="ingest",
    description=(
        "Ingest a document, note, or transcript into L0 Episodic Memory (SQLite FTS5 + dense "
        "vectors tagged with encoder_fingerprint) and extract L1 LOCAL/GLOBAL entities and "
        "n-ary hyperedges."
    ),
)
async def ingest(
    ctx: Context,
    text: str = Field(description="Document or knowledge text to ingest"),
    doc_id: str | None = Field(default=None, description="Optional stable document identifier"),
    valid_from: str | None = Field(
        default=None, description="Optional ISO-8601 start of validity window"
    ),
    valid_until: str | None = Field(
        default=None, description="Optional ISO-8601 end of validity window"
    ),
    extract_graph: bool = Field(
        default=True, description="Extract L1 dual-level entities and n-ary hyperedges"
    ),
    metadata: dict[str, Any] | None = Field(
        default=None, description="Optional JSON metadata attached to chunks"
    ),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        res = await engine.ingest(
            text=text,
            doc_id=doc_id,
            metadata=metadata,
            valid_from=valid_from,
            valid_until=valid_until,
            extract_graph=extract_graph,
        )
        return _ok(res)
    except Exception as exc:
        logger.exception("ingest failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="recall",
    description=(
        "Retrieval-First 4-tier hybrid search with complexity-driven dynamic multi-hop "
        "(hop_policy='adaptive' by default). Combines L0 (BM25 + dense), L1 (adaptive "
        "multi-hop hypergraph BFS/PPR controlled by branching complexity, diffusion entropy, "
        "subspace novelty, and seed bridges), L2 (session working & consolidated memory), and "
        "L3 (zero-reindexing GeoEmerge calibration with entropy-gated fusion). Returns "
        "structured evidence, multi-hop paths, and auditable hop_trace."
    ),
)
async def recall(
    ctx: Context,
    query: str = Field(description="Natural language question or search query"),
    mode: QueryMode = Field(
        default="hybrid",
        description="Retrieval mode: hybrid (recommended), local, global, naive, mix, bypass",
    ),
    top_k: int = Field(default=8, ge=1, le=50, description="Number of evidence chunks to return"),
    hop_policy: HopPolicy = Field(
        default="adaptive",
        description="Multi-hop expansion policy: 'adaptive' (complexity-driven default) or 'fixed'",
    ),
    max_hops: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Safety ceiling in adaptive mode, or exact hop count in fixed mode",
    ),
    session_id: str = Field(
        default="default", description="Session identifier for L2 working memory scoping"
    ),
    use_calibration: bool = Field(
        default=True, description="Apply active L3 GeoEmerge calibration profile during reranking"
    ),
    synthesize: bool = Field(
        default=False,
        description="If True and internal LLM is configured, synthesize a grounded answer",
    ),
    as_of: str | None = Field(
        default=None, description="Optional ISO-8601 timestamp for bi-temporal point-in-time recall"
    ),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        result = await engine.recall(
            query=query,
            mode=mode,
            top_k=top_k,
            max_hops=max_hops,
            hop_policy=hop_policy,
            session_id=session_id,
            use_calibration=use_calibration,
            synthesize=synthesize,
            as_of=as_of,
        )
        return _ok(result)
    except Exception as exc:
        logger.exception("recall failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="remember",
    description=(
        "Store an explicit L2 working memory fact linking multiple entities (n-ary) for the "
        "current session, with optional bi-temporal validity window."
    ),
)
async def remember(
    ctx: Context,
    description: str = Field(description="Concise factual memory or reasoning insight to retain"),
    involved_objects: list[str] = Field(
        default_factory=list,
        description="List of entity/concept names connected by this memory",
    ),
    session_id: str = Field(default="default", description="Session ID owning this working memory"),
    source_query: str | None = Field(
        default=None, description="Optional query or task that produced this insight"
    ),
    confidence: float = Field(default=0.85, ge=0.0, le=1.0, description="Confidence score [0, 1]"),
    valid_from: str | None = Field(default=None, description="Optional ISO-8601 validity start"),
    valid_until: str | None = Field(default=None, description="Optional ISO-8601 validity end"),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        res = await engine.remember(
            description=description,
            involved_objects=involved_objects,
            session_id=session_id,
            source_query=source_query,
            confidence=confidence,
            valid_from=valid_from,
            valid_until=valid_until,
        )
        return _ok(res)
    except Exception as exc:
        logger.exception("remember failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="consolidate",
    description=(
        "Run L2 -> L1 memory consolidation: deduplicate redundant working memories, supersede "
        "conflicting temporal assertions, decay/prune weak memories, and promote high-confidence "
        "n-ary facts into permanent L1 hyperedges."
    ),
)
async def consolidate(
    ctx: Context,
    session_id: str | None = Field(
        default=None, description="Optional session ID (None consolidates across all sessions)"
    ),
    decay_rate: float = Field(default=0.05, ge=0.0, le=0.5, description="Confidence decay step"),
    prune_threshold: float = Field(
        default=0.2, ge=0.0, le=0.9, description="Prune working memories below this confidence"
    ),
    promote_confidence: float = Field(
        default=0.75, ge=0.1, le=1.0, description="Minimum confidence to promote L2 -> L1"
    ),
    promote_to_l1: bool = Field(
        default=True, description="Materialize promoted n-ary memories as L1 hyperedges"
    ),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        report = await engine.consolidate(
            session_id=session_id,
            decay_rate=decay_rate,
            prune_threshold=prune_threshold,
            promote_confidence=promote_confidence,
            promote_to_l1=promote_to_l1,
        )
        return _ok(report)
    except Exception as exc:
        logger.exception("consolidate failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="calibrate",
    description=(
        "Manage L3 GeoEmerge gradient-free parametric calibration (nullspace-protected gap "
        "contraction or spectral cross-moment) applied at candidate-rerank / level-routing time "
        "with zero full-corpus re-indexing and fail-closed protection guard."
    ),
)
async def calibrate(
    ctx: Context,
    action: Literal["status", "fit", "rollback", "deactivate"] = Field(
        default="status", description="Action: status, fit, rollback, or deactivate"
    ),
    scope: CalibrationScope = Field(
        default="rerank",
        description="Target scope: rerank, level_local, level_global, query_projection",
    ),
    strategy: CalibrationStrategy = Field(
        default="nullspace_gap",
        description="Policy: nullspace_gap (AlphaEdit-style) or spectral_cross_moment",
    ),
    pairs: list[list[str]] | None = Field(
        default=None,
        description="List of [query, positive_support_text] pairs (required for action='fit')",
    ),
    preserve_texts: list[str] | None = Field(
        default=None,
        description="Optional preservation anchor texts (defaults to sampled L0 chunks)",
    ),
    rank: int = Field(default=4, ge=1, le=32, description="Low-rank calibration rank"),
    step_scale: float = Field(default=0.25, gt=0.0, le=2.0, description="Calibration step scale"),
    activate: bool = Field(default=True, description="Activate immediately if guard passes"),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        if action == "status":
            return _ok(engine.get_calibration_status())
        if action == "rollback":
            return _ok(engine.rollback_calibration(scope=scope))
        if action == "deactivate":
            return _ok(engine.deactivate_calibration(scope=scope))
        if not pairs:
            return _err("action='fit' requires non-empty pairs=[[query, support], ...]")
        parsed_pairs = [(str(p[0]), str(p[1])) for p in pairs if len(p) >= 2]
        res = await engine.calibrate(
            parsed_pairs,
            strategy=strategy,
            scope=scope,
            preserve_texts=preserve_texts,
            rank=rank,
            step_scale=step_scale,
            activate=activate,
        )
        return _ok(res)
    except Exception as exc:
        logger.exception("calibrate failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="forget",
    description=(
        "Persistently delete a document (L0 chunks + vectors + exclusive L1 items), an L1 entity, "
        "a specific L2 memory ID, or clear session memories from SQLite."
    ),
)
async def forget(
    ctx: Context,
    doc_id: str | None = Field(default=None, description="Document ID to remove"),
    entity_name: str | None = Field(default=None, description="L1 entity name to delete"),
    memory_id: int | None = Field(default=None, description="Specific L2 memory ID to delete"),
    session_id: str | None = Field(
        default=None, description="Session ID to clear when clear_all_memories=True"
    ),
    clear_all_memories: bool = Field(
        default=False, description="Clear L2 memories (for session_id or all sessions)"
    ),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        res = await engine.forget(
            doc_id=doc_id,
            entity_name=entity_name,
            memory_id=memory_id,
            session_id=session_id,
            clear_all_memories=clear_all_memories,
        )
        return _ok(res)
    except Exception as exc:
        logger.exception("forget failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="graph_ops",
    description=(
        "Inspect or curate the L1 dual-level hypergraph: inspect_entity, upsert_entity, "
        "upsert_hyperedge (n-ary), merge_entities, or export."
    ),
)
async def graph_ops(
    ctx: Context,
    action: Literal[
        "inspect_entity", "upsert_entity", "upsert_hyperedge", "merge_entities", "export"
    ] = Field(description="Graph operation to perform"),
    entity_name: str | None = Field(default=None, description="Target entity name"),
    description: str = Field(default="", description="Entity description (for upsert_entity)"),
    level: Literal["local", "global"] = Field(
        default="local", description="Hierarchy level (for upsert_entity)"
    ),
    entity_names: list[str] | None = Field(
        default=None, description="Member entity names (for upsert_hyperedge or merge_entities)"
    ),
    relation: str = Field(default="related_to", description="Relation label (for upsert_hyperedge)"),
    context: str = Field(default="", description="Context text (for upsert_hyperedge)"),
    max_hops: int = Field(default=2, ge=1, le=4, description="Hop depth for inspect_entity"),
    max_nodes: int = Field(default=100, ge=1, le=1000, description="Max nodes for export"),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        if action == "inspect_entity":
            if not entity_name:
                return _err("entity_name is required for inspect_entity")
            return _ok(await engine.get_entity_info(entity_name, max_hops=max_hops))
        if action == "upsert_entity":
            if not entity_name:
                return _err("entity_name is required for upsert_entity")
            return _ok(
                await engine.create_entity(name=entity_name, description=description, level=level)
            )
        if action == "upsert_hyperedge":
            if not entity_names or len(entity_names) < 2:
                return _err("entity_names (at least 2) is required for upsert_hyperedge")
            return _ok(
                await engine.upsert_hyperedge(
                    entity_names=entity_names, relation=relation, context=context
                )
            )
        if action == "merge_entities":
            if not entity_names or not entity_name:
                return _err("entity_names and target entity_name are required for merge_entities")
            return _ok(await engine.merge_entities(source_names=entity_names, target_name=entity_name))
        return _ok(await engine.get_knowledge_graph(max_nodes=max_nodes))
    except Exception as exc:
        logger.exception("graph_ops failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="visualize",
    description="Export the live L1/L2 unified SQLite hypergraph as Mermaid, interactive HTML, or JSON.",
)
async def visualize(
    ctx: Context,
    fmt: Literal["mermaid", "html", "json"] = Field(
        default="mermaid", description="Output format: mermaid (inline), html (file), or json"
    ),
    max_nodes: int = Field(default=60, ge=1, le=500, description="Maximum nodes to render"),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        return _ok(await engine.visualize_graph(fmt=fmt, max_nodes=max_nodes))
    except Exception as exc:
        logger.exception("visualize failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="evaluate_headroom",
    description=(
        "Run GeoEmerge-RAG cluster-paired bootstrap headroom diagnostics (oracle vs base) or "
        "2x2 Graph x Calibration 4-arm ablation analysis before/after calibration."
    ),
)
async def evaluate_headroom(
    ctx: Context,
    base_correct: list[int] = Field(description="Binary 0/1 outcomes for Arm 0 (base dense)"),
    oracle_correct: list[int] | None = Field(
        default=None, description="Binary 0/1 outcomes for oracle retrieval (headroom mode)"
    ),
    arm1_graph: list[int] | None = Field(
        default=None, description="Binary 0/1 outcomes for Arm 1 (hypergraph only)"
    ),
    arm2_calibrated: list[int] | None = Field(
        default=None, description="Binary 0/1 outcomes for Arm 2 (calibration only)"
    ),
    arm3_combined: list[int] | None = Field(
        default=None, description="Binary 0/1 outcomes for Arm 3 (hypergraph + calibration)"
    ),
    cluster_ids: list[str] | None = Field(
        default=None, description="Optional cluster/document IDs for cluster-paired bootstrap"
    ),
) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        if arm1_graph is not None and arm2_calibrated is not None and arm3_combined is not None:
            return _ok(
                engine.compare_four_arms(
                    base_correct,
                    arm1_graph,
                    arm2_calibrated,
                    arm3_combined,
                    cluster_ids=cluster_ids,
                )
            )
        if oracle_correct is None:
            return _err("Provide oracle_correct (headroom) or arm1_graph+arm2_calibrated+arm3_combined")
        return _ok(
            engine.evaluate_headroom(base_correct, oracle_correct, cluster_ids=cluster_ids)
        )
    except Exception as exc:
        logger.exception("evaluate_headroom failed: %s", exc)
        return _err(exc)


@mcp.tool(
    name="health",
    description=(
        "Inspect 4-tier cognitive memory health: L0 chunks/FTS5/stale vectors, L1 LOCAL/GLOBAL "
        "hypergraph counts, L2 working/consolidated memories, and active L3 calibration profiles."
    ),
)
async def health(ctx: Context) -> dict[str, Any]:
    try:
        engine = _get_engine(ctx)
        return _ok(await engine.get_health())
    except Exception as exc:
        logger.exception("health failed: %s", exc)
        return _err(exc)


# ==================== MCP Resources ====================


@mcp.resource("rag://health")
async def resource_health() -> str:
    """Live 4-tier engine health snapshot."""
    engine = RAGEngine.from_env()
    await engine.initialize()
    return json.dumps(await engine.get_health(), ensure_ascii=False, indent=2)


@mcp.resource("rag://graph/summary")
async def resource_graph_summary() -> str:
    """Compact summary of L1 hypergraph nodes and hyperedges."""
    engine = RAGEngine.from_env()
    await engine.initialize()
    return json.dumps(await engine.get_knowledge_graph(max_nodes=50), ensure_ascii=False, indent=2)


@mcp.resource("rag://calibration/status")
async def resource_calibration_status() -> str:
    """Active L3 GeoEmerge calibration profiles per scope."""
    engine = RAGEngine.from_env()
    await engine.initialize()
    return json.dumps(engine.get_calibration_status(), ensure_ascii=False, indent=2)


# ==================== Entrypoint ====================


def main(argv: list[str] | None = None) -> None:
    """Run the HyperHierarchicalRAG v2.0 MCP Server (stdio or streamable-http)."""
    parser = argparse.ArgumentParser(description="HyperHierarchicalRAG v2.0 MCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for HTTP transports")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,
    )
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        settings: Any = getattr(mcp, "settings", None)
        if settings is not None and hasattr(settings, "host") and hasattr(settings, "port"):
            settings.host = args.host
            settings.port = args.port
            mcp.run(transport=args.transport)
        else:
            mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
