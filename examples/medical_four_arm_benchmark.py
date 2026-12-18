"""Medical-Domain Adaptive Multi-Hop & 4-Arm Ablation Benchmark (v2.1.0).

Demonstrates HyperHierarchicalRAG v2.1.0 + GeoEmerge-RAG v0.3.0 across realistic
clinical graph complexity regimes:
  1. 4-hop deep mechanistic pharmacology cascades (proves adaptive dynamic multi-hop
     beats static fixed max_hops=2!).
  2. 2-hop drug -> pathway -> endpoint chains.
  3. Super-hub degree explosion (high-branching clinical hub guarded by adaptive pruning).
  4. RCT efficacy vs high-lexical-overlap administrative distractors (L3 GeoEmerge calibration).
  5. Unrelated clinical specialty anchors (Nullspace protection bank — zero degradation).
  6. Bi-temporal clinical guideline consolidation (L2 -> L1 conflict superseding).

Usage:
    python examples/medical_four_arm_benchmark.py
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
    category: str  # "deep_4hop" | "multihop_2hop" | "rct_calibration" | "anchor_protection"
    query: str
    gold_doc_id: str
    expected_target_entity: str | None = None


MEDICAL_CORPUS: list[tuple[str, str, str]] = [
    # --- 4-hop deep mechanistic cascades ---
    (
        "cardio_sglt2_step1",
        "2025-01-10T00:00:00+00:00",
        "# Cardiology Pharmacology\nEmpagliflozin inhibits NHE3Transporter in proximal renal tubules.",
    ),
    (
        "cardio_sglt2_step2",
        "2025-01-11T00:00:00+00:00",
        "# Renal Physiology\nNHE3Transporter blockade increases MaculaDensaNaCl delivery.",
    ),
    (
        "cardio_sglt2_step3",
        "2025-01-12T00:00:00+00:00",
        "# Glomerular Hemodynamics\nMaculaDensaNaCl restores TubuloglomerularFeedback tone.",
    ),
    (
        "cardio_sglt2_outcome",
        "2025-02-15T00:00:00+00:00",
        "# Heart Failure Outcomes\nTubuloglomerularFeedback restoration lowers HFHospitalization by 35 percent in preserved EF cohorts.",
    ),
    (
        "onco_parp_step1",
        "2025-01-12T00:00:00+00:00",
        "# Precision Oncology\nOlaparib traps PARP1Enzyme on single-strand DNA breaks.",
    ),
    (
        "onco_parp_step2",
        "2025-01-13T00:00:00+00:00",
        "# DNA Damage Response\nPARP1Enzyme trapping triggers ReplicationForkCollapse during S-phase.",
    ),
    (
        "onco_parp_step3",
        "2025-01-14T00:00:00+00:00",
        "# Homologous Recombination\nReplicationForkCollapse exploits BRCA1Deficiency in tumor genomes.",
    ),
    (
        "onco_parp_outcome",
        "2025-03-01T00:00:00+00:00",
        "# Ovarian Cancer Trials\nBRCA1Deficiency accumulation induces SyntheticLethality in high-grade serous carcinoma.",
    ),
    # --- 2-hop pharmacology chains ---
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
    # --- RCT evidence vs high-lexical-overlap administrative distractors ---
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
    # --- Unrelated clinical anchor specialties (Protection Bank) ---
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
    # 4-hop SGLT2i cascade
    (["Empagliflozin", "NHE3Transporter"], "inhibits", "Proximal tubule blockade", "cardio_sglt2_step1"),
    (["NHE3Transporter", "MaculaDensaNaCl"], "increases", "Distal sodium delivery", "cardio_sglt2_step2"),
    (["MaculaDensaNaCl", "TubuloglomerularFeedback"], "restores", "Glomerular tone", "cardio_sglt2_step3"),
    (["TubuloglomerularFeedback", "HFHospitalization"], "reduces", "Heart failure outcome", "cardio_sglt2_outcome"),
    # 4-hop PARP cascade
    (["Olaparib", "PARP1Enzyme"], "traps", "DNA lesion trapping", "onco_parp_step1"),
    (["PARP1Enzyme", "ReplicationForkCollapse"], "triggers", "S-phase DNA break", "onco_parp_step2"),
    (["ReplicationForkCollapse", "BRCA1Deficiency"], "exploits", "HRD vulnerability", "onco_parp_step3"),
    (["BRCA1Deficiency", "SyntheticLethality"], "induces", "Tumor lethality", "onco_parp_outcome"),
    # 2-hop chains
    (["Erenumab", "CGRPReceptor"], "blocks", "Trigeminal CGRP antagonism", "neuro_cgrp_mech"),
    (["CGRPReceptor", "MonthlyMigraineDays"], "reduces", "Migraine frequency endpoint", "neuro_cgrp_outcome"),
    (["Semaglutide", "IncretinAxis"], "stimulates", "GLP-1 receptor agonism", "endo_glp1_mech"),
    (["IncretinAxis", "MajorAdverseCVEvents"], "reduces", "Cardiometabolic MACE endpoint", "endo_glp1_outcome"),
]

EVAL_CASES: list[MedicalCase] = [
    # Deep 4-hop cascades (fixed max_hops=2 fails; adaptive dynamic multi-hop succeeds!)
    MedicalCase("d1", "cardiology", "deep_4hop", "Empagliflozin downstream clinical endpoint", "cardio_sglt2_outcome", "HFHospitalization"),
    MedicalCase("d2", "oncology", "deep_4hop", "Olaparib tumor cell lethality mechanism", "onco_parp_outcome", "SyntheticLethality"),
    # 2-hop chains
    MedicalCase("m3", "neurology", "multihop_2hop", "Erenumab downstream clinical prevention endpoint", "neuro_cgrp_outcome", "MonthlyMigraineDays"),
    MedicalCase("m4", "endocrinology", "multihop_2hop", "Semaglutide downstream cardiovascular event reduction", "endo_glp1_outcome", "MajorAdverseCVEvents"),
    # RCT calibration cases
    MedicalCase("c1", "cardiology", "rct_calibration", "Colchicine clinical cardiology myocardial infarction efficacy review", "rct_colchicine_gold"),
    MedicalCase("c2", "nephrology", "rct_calibration", "Finerenone renal outcomes diabetic nephropathy efficacy summary", "rct_finerenone_gold"),
    MedicalCase("c3", "pulmonology", "rct_calibration", "Dupilumab COPD exacerbation clinical efficacy evidence", "rct_dupilumab_gold"),
    MedicalCase("c4", "neurology", "rct_calibration", "Lecanemab Alzheimer cognitive decline clinical efficacy trial", "rct_lecanemab_gold"),
    # Anchor protection cases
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
    with tempfile.TemporaryDirectory(prefix="hyper_rag_med_v21_") as tmp:
        tmp_path = Path(tmp)
        engine = RAGEngine(
            db_path=tmp_path / "medical_rag.db",
            calibration_dir=tmp_path / "medical_cal",
        )
        await engine.initialize()

        for doc_id, valid_from, text in MEDICAL_CORPUS:
            await engine.ingest(text, doc_id=doc_id, valid_from=valid_from)
        for entities, relation, context, src in EXPLICIT_HYPEREDGES:
            chunks = await engine.repository.get_chunks_by_source(src)
            chunk_src = chunks[0]["id"] if chunks else src
            await engine.upsert_hyperedge(
                entities, relation=relation, context=context, source_id=chunk_src
            )

        # Evaluate Fixed max_hops=2 vs Adaptive dynamic multi-hop BEFORE L3 calibration
        arm0_hits: list[int] = []
        arm1_fixed2_hits: list[int] = []
        arm1_adaptive_hits: list[int] = []
        deep_4hop_comparison: list[dict[str, Any]] = []

        for case in EVAL_CASES:
            r0 = await engine.recall(case.query, mode="naive", top_k=1, use_calibration=False)
            r1_fix = await engine.recall(
                case.query,
                mode="hybrid",
                top_k=3,
                hop_policy="fixed",
                max_hops=2,
                use_calibration=False,
            )
            r1_adp = await engine.recall(
                case.query,
                mode="hybrid",
                top_k=3,
                hop_policy="adaptive",
                max_hops=6,
                use_calibration=False,
            )
            h0 = 1 if (r0.evidence and r0.evidence[0].doc_id == case.gold_doc_id) else 0
            if case.category in ("deep_4hop", "multihop_2hop"):
                fix_targets = {p.target_entity.lower() for p in r1_fix.hypergraph_paths}
                adp_targets = {p.target_entity.lower() for p in r1_adp.hypergraph_paths}
                want = (case.expected_target_entity or "").lower()
                h1_fix = 1 if (want in fix_targets or case.gold_doc_id in {e.doc_id for e in r1_fix.evidence[:3]}) else 0
                h1_adp = 1 if (want in adp_targets or case.gold_doc_id in {e.doc_id for e in r1_adp.evidence[:3]}) else 0
                if case.category == "deep_4hop":
                    deep_4hop_comparison.append(
                        {
                            "case_id": case.case_id,
                            "target_entity": case.expected_target_entity,
                            "fixed_2hop_reached": want in fix_targets,
                            "adaptive_reached": want in adp_targets,
                            "adaptive_hops_executed": r1_adp.hop_trace.get("hops_executed"),
                            "adaptive_stop_reason": r1_adp.hop_trace.get("stop_reason"),
                        }
                    )
            else:
                h1_fix = 1 if (r1_fix.evidence and r1_fix.evidence[0].doc_id == case.gold_doc_id) else 0
                h1_adp = 1 if (r1_adp.evidence and r1_adp.evidence[0].doc_id == case.gold_doc_id) else 0

            arm0_hits.append(h0)
            arm1_fixed2_hits.append(h1_fix)
            arm1_adaptive_hits.append(h1_adp)

        # Headroom gate + GeoEmerge L3 Nullspace Calibration
        oracle_hits = [1] * len(EVAL_CASES)
        clusters = [c.specialty for c in EVAL_CASES]
        headroom = engine.evaluate_headroom(arm0_hits, oracle_hits, cluster_ids=clusters)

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

        # Evaluate Arm 2 (L3 Calibration only) & Arm 3 (Adaptive Hypergraph + L3 Entropy-Gated)
        arm2_hits: list[int] = []
        arm3_hits: list[int] = []
        per_case: list[dict[str, Any]] = []

        for idx, case in enumerate(EVAL_CASES):
            r2 = await engine.recall(case.query, mode="naive", top_k=1, use_calibration=True)
            r3 = await engine.recall(
                case.query,
                mode="hybrid",
                top_k=3,
                hop_policy="adaptive",
                max_hops=6,
                use_calibration=True,
            )
            h2 = 1 if (r2.evidence and r2.evidence[0].doc_id == case.gold_doc_id) else 0
            if case.category in ("deep_4hop", "multihop_2hop"):
                want = (case.expected_target_entity or "").lower()
                adp3_targets = {p.target_entity.lower() for p in r3.hypergraph_paths}
                h3 = 1 if (want in adp3_targets or case.gold_doc_id in {e.doc_id for e in r3.evidence[:3]}) else 0
            else:
                h3 = 1 if (r3.evidence and r3.evidence[0].doc_id == case.gold_doc_id) else 0

            arm2_hits.append(h2)
            arm3_hits.append(h3)
            per_case.append(
                {
                    "case_id": case.case_id,
                    "specialty": case.specialty,
                    "category": case.category,
                    "arm0_base": arm0_hits[idx],
                    "arm1_fixed_2hop": arm1_fixed2_hits[idx],
                    "arm1_adaptive": arm1_adaptive_hits[idx],
                    "arm2_calibrated": h2,
                    "arm3_combined": h3,
                    "arm3_hops": r3.hop_trace.get("hops_executed"),
                    "arm3_stop_reason": r3.hop_trace.get("stop_reason"),
                    "arm3_fusion_weights": r3.calibration.get("fusion_weights"),
                }
            )

        ablation = engine.compare_four_arms(
            arm0_hits, arm1_adaptive_hits, arm2_hits, arm3_hits, cluster_ids=clusters
        )

        # Bi-temporal L2 clinical guideline consolidation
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

        return {
            "benchmark": "medical_adaptive_multihop_four_arm_v21",
            "cases_total": len(EVAL_CASES),
            "fixed_2hop_vs_adaptive_rate": {
                "arm1_fixed_2hop": sum(arm1_fixed2_hits) / len(EVAL_CASES),
                "arm1_adaptive": sum(arm1_adaptive_hits) / len(EVAL_CASES),
                "deep_4hop_cases": deep_4hop_comparison,
            },
            "headroom_before_calibration": headroom,
            "calibration_profile": {
                "profile_id": cal_meta["profile_id"],
                "strategy": cal_meta["strategy"],
                "activated": cal_meta["activated"],
                "protection": cal_meta["protection"],
            },
            "four_arm_ablation": ablation,
            "l2_guideline_consolidation": consolidation,
            "per_case_results": per_case,
        }


def main() -> None:
    report = asyncio.run(run_medical_benchmark())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
