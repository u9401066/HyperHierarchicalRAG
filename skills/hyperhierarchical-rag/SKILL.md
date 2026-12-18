---
name: hyperhierarchical-rag
description: >
  Use the HyperHierarchicalRAG v2.0 MCP server as a Retrieval-First 4-tier cognitive
  memory and calibrated hypergraph knowledge base (L0 Episodic BM25/Dense, L1 Dual-Level
  Multi-Hop Hypergraph PPR, L2 Working & Consolidated Memory, L3 GeoEmerge Low-Rank
  Calibration). Activate when recalling cross-document facts, storing session findings,
  consolidating memory, or calibrating retrieval geometry.
---

# HyperHierarchicalRAG v2.0 Agent Plugin Skill

You have access to the `hyperhierarchical-rag` MCP server, which implements a **Retrieval-First 4-Tier Cognitive Memory** system backed by unified SQLite (WAL + FTS5) and optional GeoEmerge-RAG L3 low-rank calibration.

## Core Operating Principles

1. **Retrieval-First (`synthesize=False` by default)**:
   - Call `recall` with `synthesize=False` so you receive raw ranked `evidence` chunks (with `doc_id`, `chunk_id`, `score_breakdown`), `hypergraph_paths` (multi-hop n-ary chains with PPR scores), `hop_trace` (auditable complexity & stopping diagnostics), and `working_memory`.
   - Perform the final reasoning and synthesis yourself using those grounded citations instead of delegating to a smaller internal LLM.
2. **Complexity-Driven Dynamic Multi-Hop (`hop_policy="adaptive"` by default)**:
   - Do **not** micromanage hop depth manually: `recall` automatically determines hop depth from local graph branching complexity, PPR diffusion entropy, marginal subspace novelty / effective-rank gain, and disconnected multi-seed bridge targets (`max_hops=6` is only a safety ceiling).
   - Inspect `hop_trace.stop_reason` (`direct_hit_early_stop`, `bridge_completed`, `hub_diffusion_entropy_exceeded`, `information_gain_saturated`, `frontier_exhausted`) to diagnose retrieval quality.
   - Use `hop_policy="fixed"` only when running controlled fixed-depth ablations.
3. **Choose the right recall mode**:
   - `hybrid` (default): combines L0 BM25 + L0 Dense + L1 Adaptive Multi-Hop PPR + L2 Memory + L3 Calibration via entropy-gated fusion.
   - `local`: focus on specific entities, code symbols, drugs, or concrete facts.
   - `global`: focus on cross-document themes, architecture overviews, or high-level patterns.
   - Use `as_of` (ISO-8601 timestamp) when querying historical state under bi-temporal validity windows.
4. **Use the 4-Tier Memory Lifecycle properly**:
   - **L0 + L1 (`ingest`)**: store durable documents, specifications, papers, or logs with a stable `doc_id`.
   - **L2 (`remember`)**: record verified intermediate reasoning findings or user preferences scoped to `session_id`, always passing `involved_objects` (2+ entities) when capturing relational insights.
   - **L2 -> L1 (`consolidate`)**: periodically run `consolidate` at task boundaries to deduplicate working memories, supersede outdated/conflicting facts, decay stale items, and promote high-confidence n-ary memories into permanent L1 hyperedges.
   - **L3 (`calibrate`)**: ONLY calibrate after verifying retrieval headroom via `evaluate_headroom`. Calibration applies fail-closed nullspace-protected or spectral low-rank updates during candidate reranking (zero full-corpus re-indexing). Use `action="rollback"` immediately if retrieval quality regresses.
5. **Clean deletion (`forget`)**:
   - Use `forget(doc_id=...)` to remove superseded documents or `forget(memory_id=...)` to erase incorrect memories permanently from SQLite.

## Quick Tool Reference

| Intent | MCP Tool | Key Parameters |
|---|---|---|
| Search knowledge & adaptive multi-hop paths | `recall` | `query`, `mode="hybrid"`, `hop_policy="adaptive"`, `top_k=8`, `max_hops=6`, `session_id` |
| Add documents/notes | `ingest` | `text`, `doc_id`, `valid_from`, `valid_until` |
| Save session insight | `remember` | `description`, `involved_objects`, `session_id`, `confidence` |
| Dedupe, resolve conflicts, promote L2->L1 | `consolidate` | `session_id`, `decay_rate`, `prune_threshold` |
| Calibrate reranking geometry (GeoEmerge) | `calibrate` | `action="fit"|"status"|"rollback"`, `pairs`, `strategy`, `scope` |
| Check headroom / 4-arm ablation | `evaluate_headroom` | `base_correct`, `oracle_correct` (or `arm1..arm3`) |
| Curate L1 entities/hyperedges | `graph_ops` | `action="inspect_entity"|"upsert_entity"|"upsert_hyperedge"|"merge_entities"|"export"` |
| Render live graph | `visualize` | `fmt="mermaid"|"html"|"json"` |
| Delete document or memory | `forget` | `doc_id`, `entity_name`, `memory_id`, `clear_all_memories` |
| Inspect 4-tier health & vector drift | `health` | *(none)* |
