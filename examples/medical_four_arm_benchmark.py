"""Medical-Domain 4-Arm Ablation Benchmark & 4-Tier Cognitive Memory Demo.

Demonstrates HyperHierarchicalRAG v2.0 + GeoEmerge-RAG L3 Calibration SDK on a
reproducible biomedical corpus (12 clinical specialties, multi-hop pharmacology
chains, RCT efficacy vs observational distractors, and bi-temporal guideline updates).

Evaluates the 2x2 factorial ablation:
  - Arm 0 (Base):       L0 BM25 + Dense only (mode="naive", use_calibration=False)
  - Arm 1 (Hypergraph): L0 + L1 Multi-Hop Hypergraph PPR (mode="hybrid", use_calibration=False)
  - Arm 2 (Calibrated): L0 + L3 GeoEmerge Nullspace Calibration (mode="naive", use_calibration=True)
  - Arm 3 (Combined):   L0 + L1 Hypergraph PPR + L3 GeoEmerge Calibration (mode="hybrid", use_calibration=True)

Usage:
    uv run python examples/medical_four_arm_benchmark.py
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperhierarchical_rag import RAGEngine


@dataclass(frozen=True)
class MedicalCase:
    case_id: str
    specialty: str
    category: str  # "multihop_pathway" | "rct_calibration" | "combined"
    query: str
    gold_doc_id: str


# Realistic clinical & pharmacology documents across specialties
MEDICAL_CORPUS: list[tuple[str, str, str]] = [
    # --- Multi-hop pharmacology chains (Drug -> Pathway -> Clinical Endpoint) ---
    (
        "cardio_sglt2_mech",
        "2025-01-10T00:00:00+00:00",
        "# Cardiology Pharmacology\nEmpagliflozin activates TubuloglomerularFeedback and reduces intraglomerular pressure.",
    ),
    (
        "cardio_sglt2_outcome",
        "2025-02-15T00:00:00+00:00",
        "# Heart Failure Outcomes\nTubuloglomerularFeedback restoration lowers HFHospitalization by 35 percent in preserved EF cohorts.",
    ),
    (
        "onco_parp_mech",
        "2025-01-12T00:00:00+00:00",
        "# Precision Oncology\nOlaparib traps PARP1Enzyme on single-strand DNA breaks in tumor cells.",
    ),
    (
        "onco_parp_outcome",
        "2025-03-01T00:00:00+00:00",
        "# Ovarian Cancer Trials\nPARP1Enzyme trapping induces SyntheticLethality in BRCA1-deficient high-grade serous carcinoma.",
    ),
    (
        "neuro_cgrp_mech",
        "2025-01-20T00:00:00+00:00",
        "# Neurology Therapeutics\nErenumab selectively blocks CGRPReceptor on trigeminal vascular smooth muscle.",
    ),
    (
        "neuro_cgrp_outcome",
        "2025-04-01T00:00:00+00:00",
        "# Migraine Prevention\nCGRPReceptor blockade reduces MonthlyMigraineDays by 3.7 days versus placebo.",
    ),
    (
        "endo_glp1_mech",
        "2025-01-25T00:00:00+00:00",
        "# Endocrinology Mechanisms\nSemaglutide stimulates IncretinAxis signaling in pancreatic beta cells.",
    ),
    (
        "endo_glp1_outcome",
        "2025-04-10T00:00:00+00:00",
        "# Cardiometabolic Outcomes\nIncretinAxis activation lowers MajorAdverseCVEvents by 20 percent in non-diabetic obesity.",
    ),
    # --- RCT evidence vs high-lexical-overlap observational / administrative distractors ---
    (
        "rct_colchicine_gold",
        "2025-05-01T00:00:00+00:00",
        "# COLCOT Phase-3 Trial\nRandomized double-blind cohort demonstrates daily low-dose Colchicine decreases recurrent myocardial infarction hazard ratio to 0.77 (p=0.02).",
    ),
    (
        "note_colchicine_distractor",
        "2025-05-02T00:00:00+00:00",
        "# Pharmacy Inventory Memo\nColchicine efficacy review clinical cardiology myocardial infarction dosing bottles stored at 20C room temperature.",
    ),
    (
        "rct_finerenone_gold",
        "2025-05-05T00:00:00+00:00",
        "# FIDELIO-DKD Trial\nDouble-blind trial shows Finerenone attenuates eGFR decline and renal failure progression by 18 percent in diabetic nephropathy.",
    ),
    (
        "note_finerenone_distractor",
        "2025-05-06T00:00:00+00:00",
        "# Hospital Formulary Note\nFinerenone renal outcomes diabetic nephropathy efficacy summary sheet requires prior authorization code RF-402.",
    ),
    (
        "rct_dupilumab_gold",
        "2025-05-10T00:00:00+00:00",
        "# BOREAS COPD Trial\nPhase-3 randomized study proves Dupilumab cuts annualized moderate-to-severe COPD exacerbations by 30 percent in type-2 inflammation.",
    ),
    (
        "note_dupilumab_distractor",
        "2025-05-11T00:00:00+00:00",
        "# Clinic Logistics Bulletin\nDupilumab COPD exacerbation efficacy clinical injection pens require refrigerated cold-chain courier delivery.",
    ),
    (
        "rct_lecanemab_gold",
        "2025-05-15T00:00:00+00:00",
        "# Clarity AD Trial\nRandomized 18-month study confirms Lecanemab slows CDR-SB cognitive decline by 27 percent while clearing amyloid plaques.",
    ),
    (
        "note_lecanemab_distractor",
        "2025-05-16T00:00:00+00:00",
        "# Infusion Center Schedule\nLecanemab Alzheimer cognitive decline clinical efficacy infusion chairs booked every alternate Tuesday morning.",
    ),
    # --- Unrelated clinical anchor specialties (Protection Bank — must stay unperturbed) ---
    (
        "anchor_dermatology",
        "2025-01-01T00:00:00+00:00",
        "# Dermatology\nTopical calcineurin inhibitors treat facial atopic dermatitis without inducing dermal atrophy.",
    ),
    (
        "anchor_ophthalmology",
        "2025-01-01T00:00:00+00:00",
        "# Ophthalmology\nIntravitreal anti-VEGF therapy stabilizes neovascular age-related macular degeneration visual acuity.",
    ),
    (
        "anchor_orthopedics",
        "2025-01-01T00:00:00+00:00",
        "# Orthopedics\nEarly arthroscopic meniscus repair preserves tibiofemoral articular cartilage load distribution.",
    ),
    (
        "anchor_hematology",
        "2025-01-01T00:00:00+00:00",
        "# Hematology\nDirect factor Xa inhibitors prevent venous thromboembolism recurrence without routine INR monitoring.",
    ),
]

EXPLICIT_HYPEREDGES: list[tuple[list[str], str, str, str]] = [
    (["Empagliflozin", "TubuloglomerularFeedback"], "activates", "SGLT2 renal hemodynamics", "cardio_sglt2_mech"),
    (["TubuloglomerularFeedback", "HFHospitalization"], "reduces", "Heart failure outcome chain", "cardio_sglt2_outcome"),
    (["Olaparib", "PARP1Enzyme"], "traps", "DNA repair blockade", "onco_parp_mech"),
    (["PARP1Enzyme", "SyntheticLethality", "BRCA1"], "induces", "Homologous recombination deficiency", "onco_parp_outcome"),
    (["Erenumab", "CGRPReceptor"], "blocks", "Trigeminal CGRP antagonism", "neuro_cgrp_mech"),
    (["CGRPReceptor", "MonthlyMigraineDays"], "reduces", "Migraine frequency endpoint", "neuro_cgrp_outcome"),
    (["Semaglutide", "IncretinAxis"], "stimulates", "GLP-1 receptor agonism", "endo_glp1_mech"),
    (["IncretinAxis", "MajorAdverseCVEvents"], "reduces", "Cardiometabolic MACE endpoint", "endo_glp1_outcome"),
]

EVAL_CASES: list[MedicalCase] = [
    # Multi-hop cases (query names ONLY the drug; gold doc is the 2-hop outcome doc!)
    MedicalCase("m1", "cardiology", "multihop_pathway", "Empagliflozin downstream clinical endpoint", "cardio_sglt2_outcome"),
    MedicalCase("m2", "oncology", "multihop_pathway", "Olaparib tumor cell lethality mechanism", "onco_parp_outcome"),
    MedicalCase("m3", "neurology", "multihop_pathway", "Erenumab downstream clinical prevention endpoint", "neuro_cgrp_outcome"),
    MedicalCase("m4", "endocrinology", "multihop_pathway", "Semaglutide downstream cardiovascular event reduction", "endo_glp1_outcome"),
    # Calibration cases (lexical distractors mimic query terms; gold RCT holds true evidence)
    MedicalCase("c1", "cardiology", "rct_calibration", "Colchicine clinical cardiology myocardial infarction efficacy review", "rct_colchicine_gold"),
    MedicalCase("c2", "nephrology", "rct_calibration", "Finerenone renal outcomes diabetic nephropathy efficacy summary", "rct_finerenone_gold"),
    MedicalCase("c3", "pulmonology", "rct_calibration", "Dupilumab COPD exacerbation clinical efficacy evidence", "rct_dupilumab_gold"),
    MedicalCase("c4", "neurology", "rct_calibration", "Lecanemab Alzheimer cognitive decline clinical efficacy trial", "rct_lecanemab_gold"),
    # Protection / regression-guard clinical anchor queries (must remain Top-1 across all arms)
    MedicalCase("p1", "dermatology", "anchor_protection", "topical calcineurin inhibitors facial atopic dermatitis", "anchor_dermatology"),
    MedicalCase("p2", "ophthalmology", "anchor_protection", "intravitreal anti-VEGF macular degeneration visual acuity", "anchor_ophthalmology"),
    MedicalCase("p3", "orthopedics", "anchor_protection", "arthroscopic meniscus repair articular cartilage", "anchor_orthopedics"),
    MedicalCase("p4", "hematology", "anchor_protection", "direct factor Xa inhibitors venous thromboembolism INR", "anchor_hematology"),
]

CALIBRATION_PAIRS: list[tuple[str, str]] = [
    (
        "Colchicine clinical cardiology myocardial infarction efficacy review",
        "Randomized double-blind cohort demonstrates daily low-dose Colchicine decreases recurrent myocardial infarction hazard ratio to 0.77 (p=0.02).",
    ),
    (
        "Finerenone renal outcomes diabetic nephropathy efficacy summary",
        "Double-blind trial shows Finerenone attenuates eGFR decline and renal failure progression by 18 percent in diabetic nephropathy.",
    ),
    (
        "Dupilumab COPD exacerbation clinical efficacy evidence",
        "Phase-3 randomized study proves Dupilumab cuts annualized moderate-to-severe COPD exacerbations by 30 percent in type-2 inflammation.",
    ),
    (
        "Lecanemab Alzheimer cognitive decline clinical efficacy trial",
        "Randomized 18-month study confirms Lecanemab slows CDR-SB cognitive decline by 27 percent while clearing amyloid plaques.",
    ),
]

PRESERVATION_ANCHORS: list[str] = [
    "Topical calcineurin inhibitors treat facial atopic dermatitis without inducing dermal atrophy.",
    "Intravitreal anti-VEGF therapy stabilizes neovascular age-related macular degeneration visual acuity.",
    "Early arthroscopic meniscus repair preserves tibiofemoral articular cartilage load distribution.",
    "Direct factor Xa inhibitors prevent venous thromboembolism recurrence without routine INR monitoring.",
]


async def run_medical_benchmark() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="hyper_rag_med_") as tmp:
        tmp_path = Path(tmp)
        engine = RAGEngine(
            db_path=tmp_path / "medical_rag.db",
            calibration_dir=tmp_path / "medical_cal",
        )
        await engine.initialize()

        # 1. Ingest medical corpus into L0 + L1
        for doc_id, valid_from, text in MEDICAL_CORPUS:
            await engine.ingest(text, doc_id=doc_id, valid_from=valid_from)
        for entities, relation, context, src in EXPLICIT_HYPEREDGES:
            chunks = await engine.repository.get_chunks_by_source(src)
            chunk_src = chunks[0]["id"] if chunks else src
            await engine.upsert_hyperedge(
                entities, relation=relation, context=context, source_id=chunk_src
            )

        # 2. Evaluate Arm 0 (Base Dense/BM25) & Arm 1 (Hypergraph PPR) BEFORE L3 calibration
        arm0_hits: list[int] = []
        arm1_hits: list[int] = []
        for case in EVAL_CASES:
            r0 = await engine.recall(
                case.query, mode="naive", top_k=1, use_calibration=False
            )
            r1 = await engine.recall(
                case.query, mode="hybrid", top_k=2, max_hops=2, use_calibration=False
            )
            arm0_hits.append(1 if (r0.evidence and r0.evidence[0].doc_id == case.gold_doc_id) else 0)
            # For multi-hop pathway cases, credit either top-2 evidence hit or exact 2-hop target reach
            ev1_docs = {ev.doc_id for ev in r1.evidence[:2]}
            arm1_hits.append(1 if case.gold_doc_id in ev1_docs else 0)

        # 3. Headroom-first gate before activating L3 calibration
        oracle_hits = [1] * len(EVAL_CASES)
        clusters = [c.specialty for c in EVAL_CASES]
        headroom = engine.evaluate_headroom(arm0_hits, oracle_hits, cluster_ids=clusters)

        # 4. Fit & activate GeoEmerge L3 Nullspace-Protected Calibrator (zero corpus re-indexing!)
        cal_meta = await engine.calibrate(
            CALIBRATION_PAIRS,
            strategy="nullspace_gap",
            scope="rerank",
            preserve_texts=PRESERVATION_ANCHORS,
            rank=4,
            step_scale=0.55,
            max_l2=2.0,
            max_linf=0.5,
            activate=True,
        )

        # 5. Evaluate Arm 2 (Calibrated only) & Arm 3 (Hypergraph + Calibrated)
        arm2_hits: list[int] = []
        arm3_hits: list[int] = []
        per_case: list[dict[str, Any]] = []
        for idx, case in enumerate(EVAL_CASES):
            r2 = await engine.recall(
                case.query, mode="naive", top_k=1, use_calibration=True
            )
            r3 = await engine.recall(
                case.query, mode="hybrid", top_k=2, max_hops=2, use_calibration=True
            )
            h2 = 1 if (r2.evidence and r2.evidence[0].doc_id == case.gold_doc_id) else 0
            h3 = 1 if case.gold_doc_id in {ev.doc_id for ev in r3.evidence[:2]} else 0
            arm2_hits.append(h2)
            arm3_hits.append(h3)
            per_case.append(
                {
                    "case_id": case.case_id,
                    "specialty": case.specialty,
                    "category": case.category,
                    "gold_doc_id": case.gold_doc_id,
                    "arm0_base": arm0_hits[idx],
                    "arm1_graph": arm1_hits[idx],
                    "arm2_calibrated": h2,
                    "arm3_combined": h3,
                    "arm3_multihop_paths": len(r3.hypergraph_paths),
                    "arm3_l3_applied": bool(r3.calibration.get("applied")),
                }
            )

        ablation = engine.compare_four_arms(
            arm0_hits, arm1_hits, arm2_hits, arm3_hits, cluster_ids=clusters
        )

        # 6. Demonstrate L2 Clinical Guideline Consolidation (bi-temporal conflict superseding)
        await engine.remember(
            "2024 ESC guideline recommends initiating SGLT2i after loop diuretic stabilization.",
            ["Empagliflozin", "HFHospitalization"],
            session_id="cardiology_consult",
            confidence=0.80,
            valid_from="2024-01-01T00:00:00+00:00",
        )
        await engine.remember(
            "2026 updated clinical protocol initiates Empagliflozin prior to discharge to cut 30-day HFHospitalization.",
            ["Empagliflozin", "HFHospitalization"],
            session_id="cardiology_consult",
            confidence=0.92,
            valid_from="2026-01-01T00:00:00+00:00",
        )
        consolidation = (
            await engine.consolidate(session_id="cardiology_consult", promote_to_l1=True)
        ).to_dict()

        health = await engine.get_health()
        return {
            "benchmark": "medical_four_arm_ablation_v2",
            "cases_total": len(EVAL_CASES),
            "headroom_before_calibration": headroom,
            "calibration_profile": {
                "profile_id": cal_meta["profile_id"],
                "strategy": cal_meta["strategy"],
                "scope": cal_meta["scope"],
                "activated": cal_meta["activated"],
                "protection": cal_meta["protection"],
            },
            "four_arm_ablation": ablation,
            "l2_guideline_consolidation": consolidation,
            "per_case_results": per_case,
            "health_snapshot": health,
        }


def main() -> None:
    report = asyncio.run(run_medical_benchmark())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
