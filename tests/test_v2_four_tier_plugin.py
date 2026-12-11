"""End-to-end verification of HyperHierarchicalRAG v2.0 + GeoEmerge-RAG L3 Calibration SDK.

Zero-mock tests covering:
- Fixed HyperNode deterministic IDs & InMemoryHypergraphRepository
- L0 Episodic storage (FTS5 BM25 + dense vectors + encoder_fingerprint + bi-temporal validity)
- L1 Dual-Level Hypergraph true 2-hop BFS + Personalized PageRank across disjoint hyperedges
- L2 Session Working Memory, deduplication, temporal conflict superseding, decay/prune, L2->L1 promotion
- L3 Cross-Repo GeoEmerge-RAG low-rank calibration (candidate reranking without re-indexing + rollback)
- Retrieval-First default + optional grounded LLM synthesis
- Live Mermaid/HTML visualization, FastMCP 10-tool registration, and `hyper-rag` CLI
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperhierarchical_rag import HyperNode, RAGEngine
from hyperhierarchical_rag.cli import main as cli_main
from hyperhierarchical_rag.Infrastructure.persistence.in_memory_repository import (
    InMemoryHypergraphRepository,
)
from hyperhierarchical_rag.mcp_server import mcp


@pytest.mark.asyncio
async def test_fixed_domain_id_and_in_memory_repo() -> None:
    n1 = HyperNode(name="Metformin")
    n2 = HyperNode(name="metformin ")
    assert n1.id == n2.id
    assert len(n1.id) == 16

    repo = InMemoryHypergraphRepository()
    await repo.upsert_node(n1)
    assert await repo.has_node(n1.id)
    mem_id = await repo.save_memory_point(["Metformin", "AMPK"], "Metformin activates AMPK.")
    assert len(await repo.load_all_memory_points()) == 1
    assert await repo.delete_memory_point(mem_id) is True


@pytest.mark.asyncio
async def test_four_tier_ingest_true_multihop_ppr_and_retrieval_first(tmp_path: Path) -> None:
    engine = RAGEngine(
        db_path=tmp_path / "rag.db",
        calibration_dir=tmp_path / "cal",
    )
    init = await engine.initialize()
    assert init["version"] == "2.0.0"
    assert init["mode"] == "retrieval_first"

    # Ingest two documents + explicitly connect a 2-hop disjoint hyperedge chain:
    # AlphaDrug --(inhibits)--> BetaPathway --(regulates)--> GammaOutcome
    r1 = await engine.ingest(
        "# Cardiovascular Pharmacology\n"
        "AlphaDrug inhibits BetaPathway in endothelial tissue during phase-3 RCTs.",
        doc_id="doc_alpha",
        valid_from="2025-01-01T00:00:00+00:00",
    )
    r2 = await engine.ingest(
        "# Clinical Outcomes\n"
        "BetaPathway regulates GammaOutcome and lowers systolic blood pressure by 8 mmHg.",
        doc_id="doc_gamma",
        valid_from="2025-06-01T00:00:00+00:00",
    )
    assert r1["chunks_indexed"] >= 1
    assert r2["chunks_indexed"] >= 1

    # Explicitly ensure disjoint hyperedges for deterministic 2-hop test
    await engine.upsert_hyperedge(
        ["AlphaDrug", "BetaPathway"], relation="inhibits", context="Direct inhibition", source_id="doc_alpha"
    )
    await engine.upsert_hyperedge(
        ["BetaPathway", "GammaOutcome"], relation="regulates", context="Downstream regulation", source_id="doc_gamma"
    )

    # Recall starting only from AlphaDrug -> must traverse 2 hops to reach GammaOutcome!
    result = await engine.recall("AlphaDrug mechanism", mode="hybrid", top_k=5, max_hops=2)
    assert result.answer is None  # Retrieval-First default
    assert len(result.evidence) >= 1
    assert any(ev.doc_id == "doc_alpha" for ev in result.evidence)

    reached_targets = {p.target_entity.lower(): p for p in result.hypergraph_paths}
    assert "gammaoutcome" in reached_targets
    assert reached_targets["gammaoutcome"].hops == 2
    assert reached_targets["gammaoutcome"].ppr_score > 0.0

    # Bi-temporal filtering: as_of before doc_gamma existed should exclude doc_gamma
    early = await engine.recall(
        "GammaOutcome systolic blood pressure",
        mode="hybrid",
        top_k=5,
        as_of="2025-03-01T00:00:00+00:00",
    )
    assert all(ev.doc_id != "doc_gamma" for ev in early.evidence)

    # Health check shows zero stale vectors
    h = await engine.get_health()
    assert h["status"] == "healthy"
    assert h["tiers"]["L0_episodic"]["stale_vectors"] == 0


@pytest.mark.asyncio
async def test_l2_working_memory_consolidation_conflicts_pruning_and_persistence(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "mem.db"
    engine = RAGEngine(db_path=db_file, calibration_dir=tmp_path / "cal")
    await engine.initialize()

    # 1. Duplicate working memories -> should merge & reinforce
    await engine.remember(
        "Metformin lowers hepatic glucose output via AMPK.",
        ["Metformin", "AMPK"],
        session_id="sess_1",
        confidence=0.70,
    )
    await engine.remember(
        "Metformin lowers hepatic glucose output via AMPK pathway.",
        ["Metformin", "AMPK"],
        session_id="sess_1",
        confidence=0.75,
    )

    # 2. Temporal conflict on same entity pair -> older assertion superseded
    await engine.remember(
        "Standard dosage of DrugX is 10mg daily.",
        ["DrugX", "DosageGuideline"],
        session_id="sess_1",
        confidence=0.80,
    )
    await engine.remember(
        "Updated 2026 guideline raises DrugX dosage to 25mg twice daily.",
        ["DrugX", "DosageGuideline"],
        session_id="sess_1",
        confidence=0.90,
    )

    # 3. Weak noisy memory -> should decay and be pruned
    await engine.remember(
        "Unverified rumor about UnrelatedTopic.",
        ["UnrelatedTopic"],
        session_id="sess_1",
        confidence=0.22,
    )

    report = await engine.consolidate(
        session_id="sess_1",
        decay_rate=0.05,
        prune_threshold=0.2,
        promote_confidence=0.75,
        promote_to_l1=True,
    )
    assert report.merged_duplicates >= 1
    assert report.superseded_conflicts >= 1
    assert report.pruned >= 1
    assert report.promoted_to_l1 >= 1

    # Promoted n-ary fact must now exist in L1 hypergraph
    info = await engine.get_entity_info("Metformin")
    assert info["found"] is True
    assert any(e["relation"] == "consolidated_memory" for e in info["edges"])

    # Persistent clear_memory survives engine restart (fixes v0.6 bug)
    await engine.clear_memory(session_id="sess_1")
    restarted = RAGEngine(db_path=db_file, calibration_dir=tmp_path / "cal")
    await restarted.initialize()
    remaining = await restarted.repository.query_memory_points(session_id="sess_1")
    assert len(remaining) == 0


@pytest.mark.asyncio
async def test_cross_repo_geoemerge_l3_calibration_rerank_and_rollback(tmp_path: Path) -> None:
    engine = RAGEngine(db_path=tmp_path / "cal_rag.db", calibration_dir=tmp_path / "cal_reg")
    await engine.initialize()
    assert engine.calibration.available is True

    # Ingest corpus across unrelated anchors + target medical facts
    await engine.ingest("Quantum error correction stabilizes logical qubits via surface codes.", doc_id="qec")
    await engine.ingest("PostgreSQL uses MVCC and WAL logging for durable ACID transactions.", doc_id="pg")
    await engine.ingest("Randomized controlled trial shows DrugY reduces HbA1c by 1.4 percent.", doc_id="rct_y")
    await engine.ingest("Observational note mentions DrugY packaging color and shelf storage.", doc_id="note_y")

    # Fit L3 nullspace-protected calibrator via GeoEmerge-RAG SDK
    cal_meta = await engine.calibrate(
        pairs=[
            (
                "clinical efficacy of DrugY on glycemic control",
                "Randomized controlled trial shows DrugY reduces HbA1c by 1.4 percent.",
            ),
            (
                "evidence of HbA1c reduction from DrugY trial",
                "Randomized controlled trial shows DrugY reduces HbA1c by 1.4 percent.",
            ),
        ],
        strategy="nullspace_gap",
        scope="rerank",
        preserve_texts=[
            "Quantum error correction stabilizes logical qubits via surface codes.",
            "PostgreSQL uses MVCC and WAL logging for durable ACID transactions.",
        ],
        rank=2,
        step_scale=0.3,
        activate=True,
    )
    assert cal_meta["activated"] is True
    assert cal_meta["protection"]["passed"] is True
    assert cal_meta["protection"]["max_anchor_drift"] < 1e-6

    # Recall applies L3 calibration during candidate reranking with zero full-corpus re-indexing
    res = await engine.recall("clinical efficacy of DrugY on glycemic control", top_k=4)
    assert res.calibration["applied"] is True
    assert res.calibration["profile_id"] == cal_meta["profile_id"]
    assert res.evidence[0].doc_id == "rct_y"
    assert "l3_calibrated" in res.evidence[0].score_breakdown

    # Rollback disables L3 cleanly
    rb = engine.rollback_calibration(scope="rerank")
    assert rb["restored_profile_id"] is None
    res_after = await engine.recall("clinical efficacy of DrugY on glycemic control", top_k=4)
    assert res_after.calibration["applied"] is False

    # Headroom & 4-arm ablation bridge works end-to-end
    hr = engine.evaluate_headroom([1, 0, 0, 1] * 6, [1, 1, 1, 1] * 6)
    assert hr["worth_calibrating"] is True
    ab = engine.compare_four_arms(
        [0, 0, 0, 1] * 4,
        [1, 0, 0, 1] * 4,
        [0, 1, 0, 1] * 4,
        [1, 1, 1, 1] * 4,
    )
    assert ab["effects_pp"]["interaction_synergy"]["delta_pp"] > 0.0


@pytest.mark.asyncio
async def test_grounded_synthesis_live_visualization_mcp_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_prompts: list[str] = []

    async def fake_llm(prompt: str, system_prompt: str = "") -> str:
        captured_prompts.append(prompt)
        return "Synthesized grounded answer citing [Evidence 1]."

    engine = RAGEngine(
        db_path=tmp_path / "viz.db",
        calibration_dir=tmp_path / "cal",
        llm_func=fake_llm,
    )
    await engine.initialize()
    await engine.ingest(
        "HyperHierarchicalRAG combines SQLite FTS5 with GeoEmerge low-rank calibration.",
        doc_id="arch_doc",
    )

    res = await engine.recall("How does GeoEmerge integrate?", synthesize=True)
    assert res.answer is not None and "[Evidence 1]" in res.answer
    assert len(captured_prompts) == 1
    assert "Retrieved Evidence (L0)" in captured_prompts[0]

    # Live visualization reads real SQLite L1 hypergraph (fixes v0.6 empty MemoryManager bug)
    mermaid_out = await engine.visualize_graph(fmt="mermaid")
    assert mermaid_out["node_count"] >= 2
    assert "graph LR" in mermaid_out["mermaid"]

    html_out = await engine.visualize_graph(output_dir=tmp_path, fmt="html")
    assert Path(html_out["html_path"]).exists()

    # FastMCP server exposes exactly the 10 modern orthogonal tools
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    expected_tools = {
        "ingest",
        "recall",
        "remember",
        "consolidate",
        "calibrate",
        "forget",
        "graph_ops",
        "visualize",
        "evaluate_headroom",
        "health",
    }
    assert tool_names == expected_tools


def test_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hyper-rag CLI works end-to-end against an isolated SQLite DB."""
    monkeypatch.setenv("HYPER_RAG_DB_PATH", str(tmp_path / "cli.db"))
    monkeypatch.setenv("HYPER_RAG_CALIBRATION_DIR", str(tmp_path / "cli_cal"))
    assert (
        cli_main(
            [
                "ingest",
                "--text",
                "CLI test document about Aspirin and Platelets.",
                "--doc-id",
                "cli1",
            ]
        )
        == 0
    )
    assert cli_main(["recall", "Aspirin"]) == 0
    assert cli_main(["remember", "--text", "Aspirin inhibits COX-1.", "--objects", "Aspirin,COX-1"]) == 0
    assert cli_main(["consolidate"]) == 0
    assert cli_main(["health"]) == 0
    assert cli_main(["visualize", "--format", "mermaid"]) == 0
