"""
RAGEngine (v2.0) - Retrieval-First 4-Tier Cognitive Memory & Calibrated Hypergraph RAG Engine.

Architecture:
- L0 Episodic Memory: Deterministic spanned chunks + SQLite FTS5 BM25 + dense vectors
  tagged with SHA-256 ``encoder_fingerprint`` + bi-temporal validity + access salience.
- L1 Semantic Hypergraph Memory: Dual-level (``LOCAL`` / ``GLOBAL``) entities & n-ary
  hyperedges with true multi-hop BFS + Personalized PageRank (PPR) spreading activation.
- L2 Working & Consolidated Memory: Session-scoped working memories with deduplication,
  temporal conflict superseding, decay/pruning, and high-confidence promotion to L1.
- L3 Parametric Calibration Layer (GeoEmerge-RAG): Fail-closed, nullspace-protected
  low-rank geometric calibration applied at **candidate reranking** and **level routing**
  stages — eliminating the full-corpus Index Invalidation Tax with instant rollback.

Default mode is **Retrieval-First** (returns structured evidence bundles, multi-hop
hypergraph paths, and L2 memory context for host AI agents). Optional ``synthesize=True``
synthesizes a grounded answer over the full retrieved bundle when an LLM is configured.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from hyperhierarchical_rag.config import HyperHierarchicalConfig
from hyperhierarchical_rag.Domain.entities import (
    ConsolidationReport,
    DynamicHopReport,
    EvidenceItem,
    HyperEdge,
    HyperNode,
    NodeLevel,
    RecallResult,
)
from hyperhierarchical_rag.Infrastructure.calibration import (
    CalibrationBridge,
    CalibrationScope,
    CalibrationStrategy,
)
from hyperhierarchical_rag.Infrastructure.embedding import IEmbedder, create_embedder
from hyperhierarchical_rag.Infrastructure.extraction import (
    HeuristicHypergraphExtractor,
    LLMHypergraphExtractor,
    chunk_text_deterministic,
)
from hyperhierarchical_rag.Infrastructure.persistence.sqlite_repository import (
    SQLiteUnifiedRepository,
    tokenize_bilingual,
)

logger = logging.getLogger(__name__)

QueryMode = Literal["local", "global", "hybrid", "naive", "mix", "bypass"]
HopPolicy = Literal["adaptive", "fixed"]
LLMCallable = Callable[[str, str], Awaitable[str]]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _make_default_llm_func(config: HyperHierarchicalConfig) -> LLMCallable | None:
    """Create a native async LLM callable when an external provider is explicitly configured."""
    provider = config.llm.provider
    if provider == "none":
        return None

    if provider == "ollama":
        host = config.llm.ollama_host.rstrip("/")
        model = config.llm.model

        async def ollama_llm(prompt: str, system_prompt: str = "") -> str:
            import aiohttp

            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            async with (
                aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session,
                session.post(
                    f"{host}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": config.llm.temperature},
                    },
                ) as resp,
            ):
                resp.raise_for_status()
                payload = await resp.json()
            return str(payload.get("message", {}).get("content", ""))

        return ollama_llm

    if provider == "openai" and config.llm.api_key:
        api_key = config.llm.api_key
        api_base = config.llm.api_base
        model = config.llm.model

        async def openai_llm(prompt: str, system_prompt: str = "") -> str:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=api_key, base_url=api_base)
            messages: list[dict[str, Any]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                temperature=config.llm.temperature,
                max_tokens=config.llm.max_tokens,
            )
            return str(resp.choices[0].message.content or "")

        return openai_llm

    return None


class RAGEngine:
    """Unified 4-Tier Cognitive Memory & Calibrated Hypergraph RAG Engine (v2.0)."""

    def __init__(
        self,
        config: HyperHierarchicalConfig | None = None,
        *,
        db_path: str | Path | None = None,
        calibration_dir: str | Path | None = None,
        embedder: IEmbedder | None = None,
        llm_func: LLMCallable | None = None,
    ) -> None:
        self.config = config or HyperHierarchicalConfig.from_env()
        self._db_path = str(db_path or self.config.db_path)
        self._calibration_dir = Path(calibration_dir or self.config.calibration_dir)

        self._embedder: IEmbedder = embedder or create_embedder(
            provider=self.config.embedding.provider,
            model=self.config.embedding.model,
            dimension=self.config.embedding.dimension,
            ollama_host=self.config.llm.ollama_host,
            api_key=self.config.llm.api_key,
            api_base=self.config.llm.api_base,
        )
        self._llm_func: LLMCallable | None = llm_func or _make_default_llm_func(self.config)
        self._repo = SQLiteUnifiedRepository(db_path=self._db_path)
        self._calibration = CalibrationBridge(registry_dir=self._calibration_dir)
        self._heuristic_extractor = HeuristicHypergraphExtractor()
        self._llm_extractor = (
            LLMHypergraphExtractor(self._llm_func) if self._llm_func is not None else None
        )
        self._initialized = False

    @classmethod
    def from_env(cls) -> RAGEngine:
        """Create a RAGEngine configured from environment variables (zero-config local-first)."""
        return cls(config=HyperHierarchicalConfig.from_env())

    @property
    def repository(self) -> SQLiteUnifiedRepository:
        return self._repo

    @property
    def embedder(self) -> IEmbedder:
        return self._embedder

    @property
    def calibration(self) -> CalibrationBridge:
        return self._calibration

    async def initialize(self) -> dict[str, Any]:
        """Initialize the 4-tier engine and verify storage & L3 calibration health."""
        self._initialized = True
        stats = await self._repo.get_stats()
        stale = await self._repo.count_stale_vectors(self._embedder.fingerprint)
        cal_status = self._calibration.status(encoder_fingerprint=self._embedder.fingerprint)
        return {
            "initialized": True,
            "version": "2.1.0",
            "mode": "retrieval_first",
            "db_path": self._db_path,
            "embedder": {
                "provider": self._embedder.provider,
                "model": self._embedder.model,
                "dimension": self._embedder.dimension,
                "fingerprint": self._embedder.fingerprint,
            },
            "llm_configured": self._llm_func is not None,
            "storage_stats": stats,
            "vector_health": stale,
            "calibration": cal_status,
        }

    # ==================== L0 + L1 Document Ingestion ====================

    async def ingest(
        self,
        text: str,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        chunk_max_chars: int = 800,
        chunk_overlap: int = 80,
        extract_graph: bool = True,
        use_llm_extraction: bool = False,
    ) -> dict[str, Any]:
        """Ingest a document into L0 Episodic Memory and L1 Semantic Hypergraph."""
        if not text or not text.strip():
            raise ValueError("Document text cannot be empty")
        if not self._initialized:
            await self.initialize()

        resolved_doc_id = (
            doc_id or f"doc_{hashlib.sha256(text.strip().encode('utf-8')).hexdigest()[:12]}"
        )
        effective_valid_from = valid_from or _utc_now()
        chunks = chunk_text_deterministic(
            text,
            resolved_doc_id,
            max_chars=chunk_max_chars,
            overlap_chars=chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document produced zero chunks after trimming")

        chunk_texts = [c.content for c in chunks]
        vectors = await self._embedder.embed(chunk_texts, role="document")
        fp = self._embedder.fingerprint

        doc_themes = (
            self._heuristic_extractor.extract_document_themes(text) if extract_graph else []
        )
        nodes_upserted = 0
        edges_upserted = 0
        all_nodes_to_embed: dict[str, HyperNode] = {}

        for span, vec in zip(chunks, vectors, strict=True):
            chunk_meta = dict(metadata or {})
            chunk_meta["doc_id"] = resolved_doc_id
            await self._repo.upsert_chunk(
                chunk_id=span.chunk_id,
                content=span.content,
                metadata=chunk_meta,
                source_id=resolved_doc_id,
                start_char=span.start_char,
                end_char=span.end_char,
                valid_from=effective_valid_from,
                valid_until=valid_until,
                vector=vec,
                encoder_fingerprint=fp,
            )

            if extract_graph:
                if use_llm_extraction and self._llm_extractor is not None:
                    extracted = await self._llm_extractor.extract_chunk(
                        span,
                        global_themes=doc_themes,
                        valid_from=effective_valid_from,
                        valid_until=valid_until,
                    )
                else:
                    extracted = self._heuristic_extractor.extract_chunk(
                        span,
                        global_themes=doc_themes,
                        valid_from=effective_valid_from,
                        valid_until=valid_until,
                    )
                for node in extracted.nodes:
                    all_nodes_to_embed[node.id] = node
                for edge in extracted.edges:
                    existing_edge = await self._repo.get_hyperedge(sorted(edge.node_ids))
                    if existing_edge is not None:
                        existing_edge.evolve(new_context=edge.context, weight_delta=0.05)
                        await self._repo.upsert_edge(existing_edge)
                    else:
                        await self._repo.upsert_edge(edge)
                    edges_upserted += 1

        # Batch-embed L1 hypergraph nodes so semantic seed lookup works without substring hacks
        if all_nodes_to_embed:
            node_list = list(all_nodes_to_embed.values())
            node_texts = [f"{n.name}: {n.description}" if n.description else n.name for n in node_list]
            node_vecs = await self._embedder.embed(node_texts, role="document")
            for node, nvec in zip(node_list, node_vecs, strict=True):
                node.embedding = nvec.tolist()
                node.encoder_fingerprint = fp
                await self._repo.upsert_node(node)
                nodes_upserted += 1

        return {
            "status": "ingested",
            "doc_id": resolved_doc_id,
            "chunks_indexed": len(chunks),
            "nodes_upserted": nodes_upserted,
            "edges_upserted": edges_upserted,
            "global_themes": doc_themes,
            "encoder_fingerprint": fp,
            "valid_from": effective_valid_from,
            "valid_until": valid_until,
        }

    async def insert(self, text: str, doc_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
        """Backward-compatible alias for ``ingest()``."""
        return await self.ingest(text, doc_id=doc_id, **kwargs)

    # ==================== Retrieval-First Hybrid 4-Tier Recall ====================

    async def recall(
        self,
        query: str,
        *,
        mode: QueryMode = "hybrid",
        top_k: int = 8,
        max_hops: int = 6,
        hop_policy: HopPolicy = "adaptive",
        session_id: str = "default",
        use_calibration: bool = True,
        calibration_scope: CalibrationScope | None = None,
        synthesize: bool = False,
        as_of: str | None = None,
    ) -> RecallResult:
        """Execute a Retrieval-First 4-tier recall with complexity-driven dynamic multi-hop.

        Stage 1 (Invariant Candidate Recall + Dynamic Multi-Hop):
          - L0 FTS5 BM25 + L0 Dense cosine search (fingerprint-pinned).
          - L1 Dual-Level seed selection + complexity-driven ``adaptive`` multi-hop BFS/PPR
            (``max_hops`` serves as a safety ceiling; stops early on direct hits, hub diffusion
            entropy, or information-gain saturation; continues on sparse chains or seed bridges).
            Set ``hop_policy="fixed"`` to force a static hop budget for ablations.
          - L2 Session working & consolidated memories filtered by ``as_of``.
        Stage 2 (Zero-Reindexing L3 Calibration + Entropy-Gated Fusion):
          - Applies active GeoEmerge low-rank profile to recalled candidates on-the-fly.
          - Dynamically weights L0, L1 multi-hop PPR, and L3 calibration via entropy gating.
        Stage 3 (Retrieval-First Bundle + Optional Synthesis):
          - Returns structured evidence, multi-hop paths, auditable ``hop_trace``, and L2 context.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if not self._initialized:
            await self.initialize()

        fp = self._embedder.fingerprint
        q_vec = (await self._embedder.embed([query], role="query"))[0]
        candidate_pool_k = max(32, top_k * 4)

        # ---- Stage 1A: L0 Episodic Recall (BM25 + Dense) ----
        bm25_hits = await self._repo.search_chunks_bm25(query, top_k=candidate_pool_k, as_of=as_of)
        dense_hits = await self._repo.search_chunks_dense(
            q_vec,
            top_k=candidate_pool_k,
            encoder_fingerprint=fp,
            as_of=as_of,
        )

        # ---- Stage 1B: L1 Semantic Hypergraph (Adaptive Complexity-Driven or Fixed) ----
        hypergraph_paths: list[Any] = []
        ppr_chunk_boosts: dict[str, float] = {}
        seed_count = 0
        hop_report = DynamicHopReport(
            policy=hop_policy,
            hops_executed=0,
            safety_max_hops=max_hops,
            stop_reason="bypassed_by_mode" if mode in ("naive", "bypass") else "no_seeds",
        )
        if mode not in ("naive", "bypass"):
            target_level: NodeLevel | None = None
            if mode == "local":
                target_level = NodeLevel.LOCAL
            elif mode == "global":
                target_level = NodeLevel.GLOBAL

            # Combine lexical keyword matches + high-confidence dense node matches
            seed_weights: dict[str, float] = {}
            kw_tokens = tokenize_bilingual(query)
            kw_nodes = await self._repo.find_by_keywords(kw_tokens, level=target_level)
            for node in kw_nodes[:12]:
                seed_weights[node.id] = seed_weights.get(node.id, 0.0) + 0.8

            dense_nodes = await self._repo.search_nodes_dense(
                q_vec,
                top_k=8,
                level=target_level,
                encoder_fingerprint=fp,
            )
            for node, sim in dense_nodes:
                if sim >= 0.22:
                    seed_weights[node.id] = max(seed_weights.get(node.id, 0.0), float(sim))

            # Fallback to top-2 dense nodes only when no strong lexical or dense seed matched
            if not seed_weights:
                for node, sim in dense_nodes[:2]:
                    if sim > 0.05:
                        seed_weights[node.id] = float(sim)

            seed_count = len(seed_weights)
            if seed_weights:
                if hop_policy == "adaptive":
                    l0_dense_scores = [float(s) for _, s, _ in dense_hits[:10]]
                    hypergraph_paths, node_ppr, discovered_sources, hop_report = (
                        await self._repo.expand_hypergraph_adaptive(
                            seed_weights,
                            query_vector=q_vec,
                            initial_l0_scores=l0_dense_scores,
                            safety_max_hops=max_hops,
                            top_k_paths=20,
                            as_of=as_of,
                            complexity_sdk=self._calibration.get_complexity_sdk(),
                        )
                    )
                else:
                    hypergraph_paths, node_ppr, discovered_sources = (
                        await self._repo.expand_hypergraph_multihop(
                            seed_weights,
                            max_hops=max_hops,
                            top_k_paths=20,
                            as_of=as_of,
                        )
                    )
                    max_reached = max((p.hops for p in hypergraph_paths), default=0)
                    hop_report = DynamicHopReport(
                        policy="fixed",
                        hops_executed=max_reached,
                        safety_max_hops=max_hops,
                        stop_reason="fixed_hop_budget",
                    )

                # Map high-PPR nodes back to their L0 source chunks
                top_node_ids = sorted(node_ppr, key=lambda nid: node_ppr[nid], reverse=True)[:24]
                top_nodes = await self._repo.get_nodes(top_node_ids)
                for node in top_nodes:
                    if node.source_id and not node.source_id.startswith("l2_memory:"):
                        ppr_chunk_boosts[node.source_id] = (
                            ppr_chunk_boosts.get(node.source_id, 0.0)
                            + float(node_ppr.get(node.id, 0.0))
                        )
                # Ensure deeper multi-hop path endpoints receive structural credit even when
                # PPR mass decays exponentially with hop distance (e.g. 3–5 hop sparse chains)
                for path_obj in hypergraph_paths:
                    target_node = await self._repo.get_node_by_name(path_obj.target_entity)
                    if (
                        target_node is not None
                        and target_node.source_id
                        and not target_node.source_id.startswith("l2_memory:")
                    ):
                        ppr_chunk_boosts[target_node.source_id] = max(
                            ppr_chunk_boosts.get(target_node.source_id, 0.0),
                            float(path_obj.ppr_score) + 0.02 * path_obj.hops,
                        )
                for src in discovered_sources:
                    if not src.startswith("l2_memory:") and src not in ppr_chunk_boosts:
                        ppr_chunk_boosts[src] = 0.04

        # ---- Stage 1C: L2 Working & Consolidated Memory Recall ----
        l2_memories = await self._repo.query_memory_points(
            session_id=session_id,
            include_consolidated=True,
            as_of=as_of,
            limit=50,
        )
        q_tok_set = set(tokenize_bilingual(query))
        relevant_memories: list[dict[str, Any]] = []
        for mp in l2_memories:
            mem_text = f"{' '.join(mp.involved_objects)} {mp.description}"
            m_toks = set(tokenize_bilingual(mem_text))
            overlap = len(q_tok_set & m_toks) / max(len(q_tok_set), 1) if q_tok_set else 0.0
            if overlap > 0.0 or mp.tier == "consolidated":
                entry = mp.to_dict()
                entry["relevance"] = round(overlap * mp.confidence, 4)
                relevant_memories.append(entry)
        relevant_memories.sort(key=lambda m: (m["relevance"], m["confidence"]), reverse=True)
        relevant_memories = relevant_memories[:10]

        # ---- Stage 1D: Per-Channel Invariant Candidate Collection ----
        rrf_k = 60.0
        chunk_map: dict[str, dict[str, Any]] = {}
        vec_map: dict[str, np.ndarray] = {}
        breakdown_map: dict[str, dict[str, float]] = {}
        l0_rrf: dict[str, float] = {}
        l1_rrf: dict[str, float] = {}

        for rank_idx, (chunk, score) in enumerate(bm25_hits):
            cid = chunk["id"]
            chunk_map[cid] = chunk
            breakdown_map.setdefault(cid, {})["bm25"] = float(score)
            l0_rrf[cid] = l0_rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank_idx + 1)

        for rank_idx, (chunk, score, vec) in enumerate(dense_hits):
            cid = chunk["id"]
            chunk_map[cid] = chunk
            vec_map[cid] = vec
            breakdown_map.setdefault(cid, {})["dense"] = float(score)
            l0_rrf[cid] = l0_rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank_idx + 1)

        ranked_ppr: list[tuple[str, float]] = []
        if ppr_chunk_boosts:
            ranked_ppr = sorted(ppr_chunk_boosts.items(), key=lambda kv: kv[1], reverse=True)[
                :candidate_pool_k
            ]
            missing_cids = [cid for cid, _ in ranked_ppr if cid not in chunk_map]
            if missing_cids:
                fetched = await self._repo.get_chunks(missing_cids)
                for chunk in fetched:
                    chunk_map[chunk["id"]] = chunk
            for rank_idx, (cid, ppr_val) in enumerate(ranked_ppr):
                if cid not in chunk_map:
                    continue
                breakdown_map.setdefault(cid, {})["hypergraph_ppr"] = float(ppr_val)
                l1_rrf[cid] = 1.0 / (rrf_k + rank_idx + 1)

        for cid in chunk_map:
            breakdown_map.setdefault(cid, {})["rrf"] = l0_rrf.get(cid, 0.0) + 1.2 * l1_rrf.get(
                cid, 0.0
            )

        # Fetch missing vectors for candidate pool so L3 calibration can score every candidate
        candidate_ids = sorted(
            chunk_map.keys(),
            key=lambda cid: breakdown_map.get(cid, {}).get("rrf", 0.0),
            reverse=True,
        )[:candidate_pool_k]

        missing_vec_ids = [cid for cid in candidate_ids if cid not in vec_map]
        if missing_vec_ids:
            vec_map.update(
                await self._repo.get_chunk_vectors(missing_vec_ids, encoder_fingerprint=fp)
            )

        # ---- Stage 2: L3 Calibration Rerank + Entropy-Gated Dynamic Fusion ----
        cal_telemetry: dict[str, Any] = {"applied": False, "scope": None, "profile_id": None}
        l3_rrf: dict[str, float] = {}
        l3_sim_map: dict[str, float] = {}
        l3_score_list: list[float] = []

        if use_calibration and candidate_ids and self._calibration.available:
            preferred_scopes: list[CalibrationScope] = []
            if calibration_scope is not None:
                preferred_scopes.append(calibration_scope)
            elif mode == "local":
                preferred_scopes.extend(["level_local", "rerank"])
            elif mode == "global":
                preferred_scopes.extend(["level_global", "rerank"])
            else:
                preferred_scopes.append("rerank")

            chosen_scope: CalibrationScope | None = None
            for sc in preferred_scopes:
                if self._calibration.get_active_profile(sc, encoder_fingerprint=fp) is not None:
                    chosen_scope = sc
                    break

            if chosen_scope is not None:
                vec_cids = [cid for cid in candidate_ids if cid in vec_map]
                if vec_cids:
                    cand_mat = np.stack([vec_map[cid] for cid in vec_cids], axis=0)
                    order, cal_scores, cal_telemetry = self._calibration.rerank_candidates(
                        q_vec,
                        cand_mat,
                        scope=chosen_scope,
                        encoder_fingerprint=fp,
                    )
                    l3_score_list = [float(s) for s in cal_scores[:10]]
                    for rank_pos, local_idx in enumerate(order):
                        cid = vec_cids[int(local_idx)]
                        cal_sim = float(cal_scores[rank_pos])
                        l3_sim_map[cid] = cal_sim
                        l3_rrf[cid] = 1.0 / (rrf_k + rank_pos + 1)
                        breakdown_map[cid]["l3_calibrated"] = cal_sim

        # Entropy-Gated Fusion dynamically balances L0, L1 multi-hop PPR, and L3 calibration
        fusion_weights = self._calibration.compute_entropy_gated_weights(
            l0_scores=[float(s) for _, s, _ in dense_hits[:10]],
            l1_ppr_scores=[float(v) for _, v in ranked_ppr[:10]],
            l3_cal_scores=l3_score_list,
            hops_executed=hop_report.hops_executed,
            bridges_connected=hop_report.bridges_connected,
            ppr_entropy=(
                hop_report.final_ppr_entropy if hop_report.hops_executed > 0 else None
            ),
            l3_active=bool(cal_telemetry.get("applied")),
        )
        cal_telemetry["fusion_weights"] = fusion_weights

        w_l0 = fusion_weights["l0_weight"]
        w_l1 = fusion_weights["l1_weight"]
        w_l3 = fusion_weights["l3_weight"]

        for cid in candidate_ids:
            cal_bonus = 0.025 * max(0.0, l3_sim_map.get(cid, 0.0)) if cid in l3_sim_map else 0.0
            final_val = (
                w_l0 * l0_rrf.get(cid, 0.0)
                + w_l1 * l1_rrf.get(cid, 0.0)
                + w_l3 * (l3_rrf.get(cid, 0.0) + cal_bonus)
            )
            breakdown_map[cid]["final"] = float(final_val)

        # Final ranking
        scored_ids = sorted(
            candidate_ids,
            key=lambda cid: breakdown_map[cid].get("final", breakdown_map[cid].get("rrf", 0.0)),
            reverse=True,
        )[:top_k]

        evidence: list[EvidenceItem] = []
        for cid in scored_ids:
            ch = chunk_map[cid]
            bd = breakdown_map[cid]
            final_score = float(bd.get("final", bd.get("rrf", 0.0)))
            evidence.append(
                EvidenceItem(
                    chunk_id=cid,
                    doc_id=str(ch.get("source_id") or ""),
                    content=str(ch["content"]),
                    score=round(final_score, 6),
                    score_breakdown={k: round(v, 6) for k, v in bd.items()},
                    metadata=dict(ch.get("metadata") or {}),
                    valid_from=ch.get("valid_from"),
                    valid_until=ch.get("valid_until"),
                )
            )

        await self._repo.record_chunk_access(scored_ids)

        # ---- Stage 3: Optional LLM Synthesis (strictly grounded on full evidence + paths + L2) ----
        answer: str | None = None
        if synthesize:
            answer = await self._synthesize_answer(
                query=query,
                evidence=evidence,
                hypergraph_paths=hypergraph_paths,
                working_memory=relevant_memories,
            )

        return RecallResult(
            query=query,
            mode=mode,
            session_id=session_id,
            evidence=evidence,
            hypergraph_paths=hypergraph_paths,
            working_memory=relevant_memories,
            calibration=cal_telemetry,
            hop_trace=hop_report.to_dict(),
            answer=answer,
            stats={
                "bm25_candidates": len(bm25_hits),
                "dense_candidates": len(dense_hits),
                "l1_seed_nodes": seed_count,
                "l1_hops_executed": hop_report.hops_executed,
                "l1_stop_reason": hop_report.stop_reason,
                "l1_multihop_paths": len(hypergraph_paths),
                "l2_memories_matched": len(relevant_memories),
                "candidate_pool_size": len(candidate_ids),
                "returned_evidence": len(evidence),
            },
        )

    async def _synthesize_answer(
        self,
        *,
        query: str,
        evidence: list[EvidenceItem],
        hypergraph_paths: list[Any],
        working_memory: list[dict[str, Any]],
    ) -> str:
        """Synthesize a grounded answer over L0 evidence + L1 multi-hop paths + L2 memories."""
        if self._llm_func is None:
            return (
                "No internal LLM configured (Retrieval-First mode). "
                "Use the returned `evidence`, `hypergraph_paths`, and `working_memory` directly, "
                "or set LLM_PROVIDER=ollama/openai to enable internal synthesis."
            )

        sections: list[str] = []
        if evidence:
            ev_lines = [
                f"[Evidence {i + 1} | doc={ev.doc_id} | chunk={ev.chunk_id}]\n{ev.content}"
                for i, ev in enumerate(evidence)
            ]
            sections.append("## Retrieved Evidence (L0)\n" + "\n\n".join(ev_lines))
        if hypergraph_paths:
            path_lines = [
                f"- ({p.hops}-hop, ppr={p.ppr_score:.3f}) "
                + " -> ".join(p.path_nodes)
                + f" [via {', '.join(p.via_relations)}]"
                for p in hypergraph_paths[:8]
            ]
            sections.append("## Multi-Hop Hypergraph Paths (L1)\n" + "\n".join(path_lines))
        if working_memory:
            mem_lines = [
                f"- [{m['tier']}] ({', '.join(m['involved_objects'])}): {m['description']}"
                for m in working_memory[:6]
            ]
            sections.append("## Working & Consolidated Memory (L2)\n" + "\n".join(mem_lines))

        context_block = "\n\n".join(sections) or "(No relevant context found.)"
        system_prompt = (
            "Answer the question strictly grounded in the retrieved evidence, hypergraph paths, "
            "and memory context below. Cite evidence numbers like [Evidence 1]. If evidence is "
            "insufficient, explicitly state what is missing."
        )
        user_prompt = f"{context_block}\n\nQuestion: {query}"
        return await self._llm_func(user_prompt, system_prompt)

    async def query(
        self,
        query: str,
        mode: QueryMode = "hybrid",
        top_k: int = 8,
        synthesize: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Backward-compatible query interface returning a JSON-serializable dict."""
        res = await self.recall(
            query=query,
            mode=mode,
            top_k=top_k,
            synthesize=synthesize,
            max_hops=int(kwargs.get("max_hops", 6)),
            hop_policy=kwargs.get("hop_policy", "adaptive"),
            session_id=str(kwargs.get("session_id", "default")),
            use_calibration=bool(kwargs.get("use_calibration", True)),
            as_of=kwargs.get("as_of"),
        )
        return res.to_dict()

    # ==================== L2 Working & Consolidated Memory ====================

    async def remember(
        self,
        description: str,
        involved_objects: list[str],
        *,
        session_id: str = "default",
        source_query: str | None = None,
        confidence: float = 0.85,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> dict[str, Any]:
        """Record an L2 working memory point with session scope and bi-temporal metadata."""
        if not description.strip():
            raise ValueError("Memory description cannot be empty")
        cleaned_objects = [o.strip() for o in involved_objects if o.strip()]
        if not cleaned_objects:
            cleaned_objects = self._heuristic_extractor._extract_sentence_entities(description)[:5]
        mem_id = await self._repo.save_memory_point(
            involved_objects=cleaned_objects,
            description=description.strip(),
            source_query=source_query,
            session_id=session_id,
            tier="working",
            confidence=confidence,
            valid_from=valid_from,
            valid_until=valid_until,
        )
        return {
            "status": "remembered",
            "memory_id": mem_id,
            "session_id": session_id,
            "tier": "working",
            "involved_objects": cleaned_objects,
            "confidence": confidence,
        }

    async def consolidate(
        self,
        *,
        session_id: str | None = None,
        decay_rate: float = 0.05,
        prune_threshold: float = 0.2,
        promote_confidence: float = 0.75,
        promote_to_l1: bool = True,
    ) -> ConsolidationReport:
        """Run L2 consolidation: merge duplicates, supersede conflicts, decay/prune, promote to L1."""
        return await self._repo.consolidate_memories(
            session_id=session_id,
            decay_rate=decay_rate,
            prune_threshold=prune_threshold,
            promote_confidence=promote_confidence,
            promote_to_l1=promote_to_l1,
        )

    # ==================== L3 Parametric Calibration (GeoEmerge-RAG) ====================

    async def calibrate(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        strategy: CalibrationStrategy = "nullspace_gap",
        scope: CalibrationScope = "rerank",
        preserve_texts: Sequence[str] | None = None,
        rank: int = 4,
        step_scale: float = 0.25,
        max_l2: float = 2.0,
        max_linf: float = 0.5,
        max_protection_drift: float = 1e-3,
        activate: bool = True,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Fit & activate a fail-closed GeoEmerge L3 low-rank calibration profile.

        If ``preserve_texts`` is omitted, automatically samples existing L0 chunk vectors
        as the preservation anchor bank so unrelated memories remain untouched.
        """
        if not pairs:
            raise ValueError("At least one (query, support_text) pair is required for calibration")

        q_texts = [p[0] for p in pairs]
        s_texts = [p[1] for p in pairs]
        q_vecs = await self._embedder.embed(q_texts, role="query")
        s_vecs = await self._embedder.embed(s_texts, role="document")

        preserve_bank: np.ndarray | None
        if preserve_texts:
            preserve_bank = await self._embedder.embed(list(preserve_texts), role="document")
        else:
            preserve_bank = await self._repo.sample_chunk_vectors(
                limit=min(32, max(4, self._embedder.dimension // 8)),
                encoder_fingerprint=self._embedder.fingerprint,
            )

        return self._calibration.fit_and_activate(
            q_vecs,
            s_vecs,
            preserve_bank,
            encoder_fingerprint=self._embedder.fingerprint,
            strategy=strategy,
            scope=scope,
            rank=rank,
            step_scale=step_scale,
            max_l2=max_l2,
            max_linf=max_linf,
            max_protection_drift=max_protection_drift,
            activate=activate,
            profile_id=profile_id,
        )

    def rollback_calibration(self, scope: CalibrationScope = "rerank") -> dict[str, Any]:
        """Instantly roll back the active L3 calibration profile for ``scope``."""
        return self._calibration.rollback(scope)

    def deactivate_calibration(self, scope: CalibrationScope = "rerank") -> dict[str, Any]:
        """Disable L3 calibration for ``scope`` while keeping rollback history."""
        return self._calibration.deactivate(scope)

    def get_calibration_status(self) -> dict[str, Any]:
        return self._calibration.status(encoder_fingerprint=self._embedder.fingerprint)

    def evaluate_headroom(
        self,
        base_correct: Sequence[bool | int],
        oracle_correct: Sequence[bool | int],
        *,
        cluster_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return self._calibration.evaluate_headroom(
            base_correct, oracle_correct, cluster_ids=cluster_ids
        )

    def compare_four_arms(
        self,
        arm0_base: Sequence[bool | int],
        arm1_graph: Sequence[bool | int],
        arm2_calibrated: Sequence[bool | int],
        arm3_combined: Sequence[bool | int],
        *,
        cluster_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return self._calibration.compare_four_arms(
            arm0_base, arm1_graph, arm2_calibrated, arm3_combined, cluster_ids=cluster_ids
        )

    # ==================== Forget / Persistent Deletion ====================

    async def forget(
        self,
        *,
        doc_id: str | None = None,
        entity_name: str | None = None,
        memory_id: int | None = None,
        session_id: str | None = None,
        clear_all_memories: bool = False,
    ) -> dict[str, Any]:
        """Persistently delete a document (L0+L1), entity (L1), or memory point(s) (L2)."""
        outcome: dict[str, Any] = {}
        if doc_id:
            outcome["document"] = await self._repo.delete_by_source_id(doc_id)
        if entity_name:
            node = await self._repo.get_node_by_name(entity_name)
            deleted = await self._repo.delete_node(node.id) if node else False
            outcome["entity_deleted"] = deleted
        if memory_id is not None:
            outcome["memory_deleted"] = await self._repo.delete_memory_point(memory_id)
        if clear_all_memories:
            await self._repo.clear_memory_points(session_id=session_id)
            outcome["memories_cleared"] = True
            outcome["session_id"] = session_id
        return outcome

    async def delete_by_doc_id(self, doc_id: str) -> dict[str, Any]:
        return await self.forget(doc_id=doc_id)

    async def clear_memory(self, session_id: str | None = None) -> dict[str, Any]:
        return await self.forget(session_id=session_id, clear_all_memories=True)

    # ==================== L1 Knowledge Graph Operations ====================

    async def create_entity(
        self,
        name: str,
        description: str = "",
        *,
        level: Literal["local", "global"] = "local",
        keywords: list[str] | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        vec = (await self._embedder.embed([f"{name}: {description}"], role="document"))[0]
        node = HyperNode(
            name=name,
            description=description,
            level=NodeLevel.GLOBAL if level == "global" else NodeLevel.LOCAL,
            keywords=keywords or tokenize_bilingual(name),
            embedding=vec.tolist(),
            source_id=source_id,
            encoder_fingerprint=self._embedder.fingerprint,
        )
        await self._repo.upsert_node(node)
        return node.to_dict()

    async def upsert_hyperedge(
        self,
        entity_names: list[str],
        relation: str,
        *,
        context: str = "",
        weight: float = 0.85,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        if len(entity_names) < 2:
            raise ValueError("A hyperedge requires at least 2 entities")
        node_ids: set[str] = set()
        for name in entity_names:
            existing = await self._repo.get_node_by_name(name)
            if existing is None:
                created = await self.create_entity(name, source_id=source_id)
                node_ids.add(str(created["id"]))
            else:
                node_ids.add(existing.id)
        edge = HyperEdge(
            node_ids=node_ids,
            relation=relation,
            weight=weight,
            context=context,
            source_id=source_id,
        )
        await self._repo.upsert_edge(edge)
        return edge.to_dict()

    async def get_entity_info(self, entity_name: str, max_hops: int = 1) -> dict[str, Any]:
        node = await self._repo.get_node_by_name(entity_name)
        if node is None:
            return {"found": False, "entity_name": entity_name}
        edges = await self._repo.get_edges_for_node(node.id)
        neighbors = await self._repo.find_connected_nodes(node.id, max_hops=max_hops)
        return {
            "found": True,
            "node": node.to_dict(),
            "edges": [e.to_dict() for e in edges],
            "neighbors": [{"id": n.id, "name": n.name, "level": n.level.value} for n in neighbors],
        }

    async def merge_entities(
        self, source_names: list[str], target_name: str
    ) -> dict[str, Any]:
        ids: list[str] = []
        for name in source_names:
            node = await self._repo.get_node_by_name(name)
            if node is not None:
                ids.append(node.id)
        merged = await self._repo.merge_nodes(ids, target_name)
        return {"merged": merged is not None, "target": merged.to_dict() if merged else None}

    async def get_knowledge_graph(self, max_nodes: int = 100) -> dict[str, Any]:
        nodes = await self._repo.list_all_nodes(limit=max_nodes)
        node_id_set = {n.id for n in nodes}
        all_edges = await self._repo.list_all_edges(limit=max_nodes * 4)
        edges = [e for e in all_edges if e.node_ids & node_id_set]
        return {
            "nodes": [
                {
                    "id": n.id,
                    "name": n.name,
                    "level": n.level.value,
                    "description": n.description[:160],
                }
                for n in nodes
            ],
            "edges": [
                {
                    "id": e.id,
                    "node_ids": sorted(e.node_ids),
                    "relation": e.relation,
                    "weight": e.weight,
                    "arity": e.arity,
                }
                for e in edges
            ],
        }

    # ==================== Visualization & Health ====================

    async def visualize_graph(
        self,
        *,
        output_dir: str | Path | None = None,
        fmt: Literal["mermaid", "html", "json"] = "mermaid",
        max_nodes: int = 60,
    ) -> dict[str, Any]:
        """Visualize the live L1/L2 unified SQLite hypergraph as Mermaid, HTML, or JSON."""
        nodes = await self._repo.list_all_nodes(limit=max_nodes)
        edges = await self._repo.list_all_edges(limit=max_nodes * 3)
        node_map = {n.id: n for n in nodes}

        if fmt == "json":
            return await self.get_knowledge_graph(max_nodes=max_nodes)

        if fmt == "mermaid":
            lines = ["graph LR"]
            for n in nodes:
                safe_label = n.name.replace('"', "'")
                if n.level == NodeLevel.GLOBAL:
                    lines.append(f'    N_{n.id}["GLOBAL: {safe_label}"]')
                else:
                    lines.append(f'    N_{n.id}("{safe_label}")')
            for idx, e in enumerate(edges[:80]):
                members = [nid for nid in sorted(e.node_ids) if nid in node_map]
                if len(members) < 2:
                    continue
                rel = (e.relation or "rel").replace('"', "'")
                if len(members) == 2:
                    lines.append(f'    N_{members[0]} -->|"{rel}"| N_{members[1]}')
                else:
                    hub = f"HE_{idx}"
                    lines.append(f'    {hub}{{"{rel} ({len(members)}-ary)"}}')
                    for m in members:
                        lines.append(f"    N_{m} --- {hub}")
            return {
                "format": "mermaid",
                "node_count": len(nodes),
                "edge_count": len(edges),
                "mermaid": "\n".join(lines),
            }

        # Interactive HTML using HypergraphVisualizer on live SQLite nodes/edges
        from hyperhierarchical_rag.visualization.hypergraph_viz import HypergraphVisualizer

        out_root = Path(output_dir or Path(self._db_path).parent) / "visualizations"
        out_root.mkdir(parents=True, exist_ok=True)
        valid_edges = [e for e in edges if e.node_ids.issubset(node_map.keys())]
        viz = HypergraphVisualizer(output_dir=out_root)
        html_path = viz.to_html(
            nodes=nodes,
            edges=valid_edges,
            title="HyperHierarchicalRAG v2 Live Hypergraph",
            filename="hypergraph_live.html",
        )
        return {
            "format": "html",
            "node_count": len(nodes),
            "edge_count": len(valid_edges),
            "html_path": str(html_path),
        }

    async def get_health(self) -> dict[str, Any]:
        stats = await self._repo.get_stats()
        vector_health = await self._repo.count_stale_vectors(self._embedder.fingerprint)
        cal_status = self.get_calibration_status()
        return {
            "status": "healthy" if vector_health["stale_vectors"] == 0 else "degraded_stale_vectors",
            "version": "2.1.0",
            "mode": "retrieval_first",
            "db_path": self._db_path,
            "embedder": {
                "provider": self._embedder.provider,
                "model": self._embedder.model,
                "dimension": self._embedder.dimension,
                "fingerprint": self._embedder.fingerprint,
            },
            "llm_configured": self._llm_func is not None,
            "tiers": {
                "L0_episodic": {
                    "chunks": stats["chunks"],
                    "vectors": stats["chunk_vectors"],
                    "fts5_enabled": stats["fts5_enabled"],
                    "stale_vectors": vector_health["stale_vectors"],
                },
                "L1_semantic_hypergraph": {
                    "total_nodes": stats["nodes"],
                    "local_nodes": stats["local_nodes"],
                    "global_nodes": stats["global_nodes"],
                    "hyperedges": stats["edges"],
                },
                "L2_working_consolidated": {
                    "working_memories": stats["working_memories"],
                    "consolidated_memories": stats["consolidated_memories"],
                    "total_records": stats["memory_points"],
                },
                "L3_parametric_calibration": cal_status,
            },
        }

    async def get_graph_stats(self) -> dict[str, Any]:
        return await self._repo.get_stats()

    def get_status(self) -> dict[str, Any]:
        return {
            "initialized": self._initialized,
            "version": "2.0.0",
            "db_path": self._db_path,
            "embedder_fingerprint": self._embedder.fingerprint,
            "calibration": self.get_calibration_status(),
            "env_geoemerge_path": os.getenv("GEOEMERGE_REPO_PATH"),
        }
