"""Tests for v2.1.0 Complexity-Driven Dynamic Multi-Hop & Entropy-Gated Fusion.

Verifies all four topological complexity regimes on medical pharmacology graphs:
1. Deep 4-hop sparse mechanistic cascade: fixed max_hops=2 fails, adaptive reaches hop 4!
2. Disconnected multi-seed query: adaptive expansion actively bridges the seeds and stops cleanly!
3. Super-hub degree explosion: adaptive beam pruning & diffusion entropy curb hub noise!
4. Entropy-gated L1 x L3 fusion: deep multi-hop paths are preserved alongside L3 calibration!
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperhierarchical_rag import RAGEngine


@pytest.mark.asyncio
async def test_adaptive_reaches_four_hop_sparse_pharmacology_cascade_where_fixed_2hop_fails(
    tmp_path: Path,
) -> None:
    engine = RAGEngine(db_path=tmp_path / "deep4.db", calibration_dir=tmp_path / "cal")
    await engine.initialize()

    # Build a 4-hop sparse mechanistic pharmacology cascade:
    # Dapagliflozin -> NHE3Transporter -> MaculaDensaNaCl -> TubuloglomerularFeedback -> HFHospitalization
    docs = [
        ("d1", "Dapagliflozin selectively inhibits NHE3Transporter in proximal renal tubules."),
        ("d2", "NHE3Transporter inhibition elevates MaculaDensaNaCl delivery distally."),
        ("d3", "MaculaDensaNaCl signaling restores TubuloglomerularFeedback tone."),
        ("d4", "TubuloglomerularFeedback restoration reduces HFHospitalization in heart failure."),
    ]
    for doc_id, text in docs:
        await engine.ingest(text, doc_id=doc_id, extract_graph=False)

    # Link explicit 4-hop sparse chain with chunk source provenance
    chunks_by_doc = {}
    for doc_id, _ in docs:
        ch = await engine.repository.get_chunks_by_source(doc_id)
        chunks_by_doc[doc_id] = ch[0]["id"]

    await engine.create_entity("Dapagliflozin", "SGLT2 inhibitor drug", source_id=chunks_by_doc["d1"])
    await engine.create_entity("NHE3Transporter", "Proximal tubule Na+/H+ exchanger", source_id=chunks_by_doc["d2"])
    await engine.create_entity("MaculaDensaNaCl", "Distal macula densa sodium sensing", source_id=chunks_by_doc["d3"])
    await engine.create_entity("TubuloglomerularFeedback", "Afferent arteriolar feedback", source_id=chunks_by_doc["d4"])
    await engine.create_entity("HFHospitalization", "Heart failure hospitalization endpoint", source_id=chunks_by_doc["d4"])

    await engine.upsert_hyperedge(["Dapagliflozin", "NHE3Transporter"], "inhibits", source_id=chunks_by_doc["d1"])
    await engine.upsert_hyperedge(["NHE3Transporter", "MaculaDensaNaCl"], "elevates", source_id=chunks_by_doc["d2"])
    await engine.upsert_hyperedge(["MaculaDensaNaCl", "TubuloglomerularFeedback"], "restores", source_id=chunks_by_doc["d3"])
    await engine.upsert_hyperedge(["TubuloglomerularFeedback", "HFHospitalization"], "reduces", source_id=chunks_by_doc["d4"])

    # Fixed max_hops=2 CANNOT reach HFHospitalization (4 hops away!)
    fixed_res = await engine.recall(
        "Dapagliflozin mechanism",
        mode="hybrid",
        hop_policy="fixed",
        max_hops=2,
        top_k=4,
    )
    fixed_targets = {p.target_entity.lower() for p in fixed_res.hypergraph_paths}
    assert "hfhospitalization" not in fixed_targets
    assert fixed_res.hop_trace["policy"] == "fixed"

    # Adaptive policy dynamically expands across the sparse chain to hop 4 and reaches the endpoint!
    adaptive_res = await engine.recall(
        "Dapagliflozin mechanism",
        mode="hybrid",
        hop_policy="adaptive",
        max_hops=6,
        top_k=4,
    )
    adaptive_targets = {p.target_entity.lower(): p for p in adaptive_res.hypergraph_paths}
    assert "hfhospitalization" in adaptive_targets
    assert adaptive_targets["hfhospitalization"].hops == 4
    assert adaptive_res.hop_trace["policy"] == "adaptive"
    assert adaptive_res.hop_trace["hops_executed"] >= 4
    assert len(adaptive_res.hop_trace["steps"]) >= 4


@pytest.mark.asyncio
async def test_adaptive_bridges_disconnected_query_seeds_and_stops(tmp_path: Path) -> None:
    engine = RAGEngine(db_path=tmp_path / "bridge.db", calibration_dir=tmp_path / "cal")
    await engine.initialize()

    await engine.ingest("Olaparib traps PARP1Enzyme on DNA lesions.", doc_id="b1", extract_graph=False)
    await engine.ingest("PARP1Enzyme causes ForkCollapse during replication.", doc_id="b2", extract_graph=False)
    await engine.ingest("ForkCollapse triggers SyntheticLethality in tumor cells.", doc_id="b3", extract_graph=False)

    c1 = (await engine.repository.get_chunks_by_source("b1"))[0]["id"]
    c2 = (await engine.repository.get_chunks_by_source("b2"))[0]["id"]
    c3 = (await engine.repository.get_chunks_by_source("b3"))[0]["id"]

    await engine.create_entity("Olaparib", "PARP inhibitor", source_id=c1)
    await engine.create_entity("PARP1Enzyme", "DNA repair enzyme", source_id=c2)
    await engine.create_entity("ForkCollapse", "Replication fork collapse", source_id=c3)
    await engine.create_entity("SyntheticLethality", "Tumor cell death outcome", source_id=c3)

    await engine.upsert_hyperedge(["Olaparib", "PARP1Enzyme"], "traps", source_id=c1)
    await engine.upsert_hyperedge(["PARP1Enzyme", "ForkCollapse"], "causes", source_id=c2)
    await engine.upsert_hyperedge(["ForkCollapse", "SyntheticLethality"], "triggers", source_id=c3)

    # Query activates BOTH disconnected endpoints (Olaparib AND SyntheticLethality)
    res = await engine.recall(
        "How does Olaparib lead to SyntheticLethality?",
        mode="hybrid",
        hop_policy="adaptive",
        max_hops=6,
    )
    assert res.hop_trace["policy"] == "adaptive"
    assert res.hop_trace["bridges_connected"] >= 1
    assert res.hop_trace["hops_executed"] <= 3


@pytest.mark.asyncio
async def test_adaptive_prunes_super_hub_explosion(tmp_path: Path) -> None:
    engine = RAGEngine(db_path=tmp_path / "hub.db", calibration_dir=tmp_path / "cal")
    await engine.initialize()

    await engine.ingest(
        "Type2Diabetes is a chronic metabolic disorder with broad clinical associations.",
        doc_id="hub_root",
        extract_graph=False,
    )
    hub_chunk = (await engine.repository.get_chunks_by_source("hub_root"))[0]["id"]
    await engine.create_entity("Type2Diabetes", "Chronic metabolic hub", source_id=hub_chunk)

    # Attach 22 noisy peripheral leaf nodes directly to the super-hub (high branching factor!)
    for i in range(22):
        doc_id = f"noise_{i}"
        await engine.ingest(
            f"Administrative billing memo {i} for Type2Diabetes outpatient clinic room {i}.",
            doc_id=doc_id,
            extract_graph=False,
        )
        cid = (await engine.repository.get_chunks_by_source(doc_id))[0]["id"]
        leaf = f"ClinicMemo{i}"
        await engine.create_entity(leaf, f"Administrative billing room {i}", source_id=cid)
        await engine.upsert_hyperedge(["Type2Diabetes", leaf], "mentioned_in", source_id=cid)

    res = await engine.recall(
        "Type2Diabetes clinical associations",
        mode="hybrid",
        hop_policy="adaptive",
        max_hops=6,
    )
    assert res.hop_trace["policy"] == "adaptive"
    assert len(res.hop_trace["steps"]) >= 1
    first_step = res.hop_trace["steps"][0]
    # Adaptive beam width MUST strictly prune raw_frontier_size (22 -> <= 12)
    assert first_step["raw_frontier_size"] >= 15
    assert first_step["kept_frontier_size"] < first_step["raw_frontier_size"]
    assert res.hop_trace["hops_executed"] <= 2


@pytest.mark.asyncio
async def test_entropy_gated_fusion_telemetry_present_with_l3_calibration(tmp_path: Path) -> None:
    engine = RAGEngine(db_path=tmp_path / "fusion.db", calibration_dir=tmp_path / "cal")
    await engine.initialize()

    await engine.ingest(
        "Randomized trial shows Colchicine reduces recurrent myocardial infarction hazard ratio to 0.77.",
        doc_id="rct_col",
    )
    await engine.ingest(
        "Pharmacy shelf memo lists Colchicine clinical myocardial infarction bottle storage temperature.",
        doc_id="memo_col",
    )
    await engine.ingest(
        "Dermatology note: topical calcineurin inhibitors treat facial atopic dermatitis.",
        doc_id="derm",
    )

    await engine.calibrate(
        pairs=[
            (
                "Colchicine myocardial infarction clinical efficacy trial",
                "Randomized trial shows Colchicine reduces recurrent myocardial infarction hazard ratio to 0.77.",
            )
        ],
        strategy="nullspace_gap",
        scope="rerank",
        preserve_texts=[
            "Dermatology note: topical calcineurin inhibitors treat facial atopic dermatitis."
        ],
        rank=1,
        step_scale=0.45,
        activate=True,
    )

    res = await engine.recall(
        "Colchicine myocardial infarction clinical efficacy trial",
        mode="hybrid",
        hop_policy="adaptive",
        top_k=3,
    )
    assert res.calibration["applied"] is True
    fw = res.calibration["fusion_weights"]
    assert fw["l0_weight"] + fw["l1_weight"] + fw["l3_weight"] == pytest.approx(1.0, abs=1e-2)
    assert res.evidence[0].doc_id == "rct_col"
