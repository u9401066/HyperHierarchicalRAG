"""L3 Parametric Calibration Bridge connecting HyperHierarchicalRAG to GeoEmerge-RAG.

Resolves the Index Invalidation Tax and Capacity Limit traps:
1. Primary corpus & hypergraph indices (L0/L1) stay completely invariant.
2. Calibration profiles (``Delta = scale * left @ right``) from GeoEmerge-RAG's
   ``src.calibration`` SDK are applied on-the-fly during **candidate reranking**
   and **LOCAL/GLOBAL level routing**, requiring ZERO full-corpus re-indexing.
3. Fail-closed protection guard (nullspace orthogonality + anchor drift + norm
   budgets) and atomic per-scope rollback prevent catastrophic retrieval drift.

Automatically imports GeoEmerge-RAG's ``src.calibration`` SDK when installed or
located at ``GEOEMERGE_REPO_PATH`` / sibling ``../GeoEmerge-RAG`` directory.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

CalibrationStrategy = Literal["nullspace_gap", "spectral_cross_moment"]
CalibrationScope = Literal[
    "rerank",
    "level_local",
    "level_global",
    "query_projection",
    "linear_layer",
]


def _resolve_geoemerge_sdk() -> Any | None:
    """Locate and import ``src.calibration`` from GeoEmerge-RAG if available."""
    try:
        import src.calibration as cal_mod  # type: ignore[import-not-found]

        return cal_mod
    except ImportError:
        pass

    candidate_paths: list[Path] = []
    env_path = os.getenv("GEOEMERGE_REPO_PATH")
    if env_path:
        candidate_paths.append(Path(env_path))
    # Sibling workspace convention: <parent>/GeoEmerge-RAG alongside <parent>/HyperHierarchicalRAG
    repo_root = Path(__file__).resolve().parents[4]
    candidate_paths.append(repo_root.parent / "GeoEmerge-RAG")

    for path in candidate_paths:
        src_dir = path / "src"
        if (src_dir / "calibration" / "__init__.py").exists():
            str_path = str(path)
            if str_path not in sys.path:
                sys.path.insert(0, str_path)
            # Handle namespace collision when CWD also contains a `src/` folder
            existing_src = sys.modules.get("src")
            if existing_src is not None and hasattr(existing_src, "__path__"):
                str_src = str(src_dir)
                if str_src not in existing_src.__path__:
                    existing_src.__path__.append(str_src)
            try:
                import src.calibration as cal_mod  # type: ignore[import-not-found]

                logger.info("Loaded GeoEmerge-RAG calibration SDK from %s", path)
                return cal_mod
            except ImportError as exc:
                logger.warning("Failed importing GeoEmerge-RAG calibration SDK from %s: %s", path, exc)
    return None


class CalibrationBridge:
    """Facade over GeoEmerge-RAG's CalibrationRegistry, policies, and headroom diagnostics."""

    def __init__(self, registry_dir: Path | str) -> None:
        self._registry_dir = Path(registry_dir)
        self._sdk: Any = _resolve_geoemerge_sdk()
        self._registry: Any = (
            self._sdk.CalibrationRegistry(self._registry_dir) if self._sdk is not None else None
        )

    @property
    def available(self) -> bool:
        return self._sdk is not None and self._registry is not None

    @property
    def registry_dir(self) -> Path:
        return self._registry_dir

    def _require_sdk(self) -> tuple[Any, Any]:
        if self._sdk is None or self._registry is None:
            raise RuntimeError(
                "GeoEmerge-RAG calibration SDK is not available. "
                "Set GEOEMERGE_REPO_PATH to the GeoEmerge-RAG repository or install geo-emerge-rag."
            )
        return self._sdk, self._registry

    def fit_and_activate(
        self,
        queries: np.ndarray,
        supports: np.ndarray,
        preserve_bank: np.ndarray | None,
        *,
        encoder_fingerprint: str,
        strategy: CalibrationStrategy = "nullspace_gap",
        scope: CalibrationScope = "rerank",
        rank: int = 4,
        step_scale: float = 0.25,
        max_l2: float = 2.0,
        max_linf: float = 0.5,
        max_protection_drift: float = 1e-3,
        activate: bool = True,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Fit a gradient-free calibration profile, run fail-closed guard, and optionally activate."""
        sdk, registry = self._require_sdk()
        budget = sdk.CalibrationBudget(
            rank=rank,
            step_scale=step_scale,
            max_l2=max_l2,
            max_linf=max_linf,
            max_protection_drift=max_protection_drift,
        )
        if strategy == "nullspace_gap":
            profile = sdk.fit_nullspace_gap_calibrator(
                queries,
                supports,
                preserve_bank,
                encoder_fingerprint=encoder_fingerprint,
                scope=scope,
                budget=budget,
                profile_id=profile_id,
            )
        elif strategy == "spectral_cross_moment":
            profile = sdk.fit_spectral_relation_calibrator(
                queries,
                supports,
                preserve_bank,
                encoder_fingerprint=encoder_fingerprint,
                scope=scope,
                budget=budget,
                profile_id=profile_id,
            )
        else:
            raise ValueError(f"Unknown calibration strategy: {strategy}")

        passed = profile.protection.passed if profile.protection else True
        should_activate = activate and passed
        registry.save(profile, activate=should_activate)
        meta = profile.metadata_dict()
        meta["activated"] = should_activate
        return dict(meta)

    def get_active_profile(
        self,
        scope: CalibrationScope,
        *,
        encoder_fingerprint: str | None = None,
    ) -> Any | None:
        if self._registry is None:
            return None
        try:
            return self._registry.get_active(
                scope,
                expected_encoder_fingerprint=encoder_fingerprint,
            )
        except ValueError as exc:
            # Fail-closed on encoder fingerprint mismatch: do NOT silently apply mismatched Delta
            logger.warning("Skipping L3 calibration for scope=%s: %s", scope, exc)
            return None

    def rerank_candidates(
        self,
        query_vector: np.ndarray,
        candidate_vectors: np.ndarray,
        *,
        scope: CalibrationScope = "rerank",
        encoder_fingerprint: str | None = None,
        asymmetric_query_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Rerank a recalled candidate pool with the active L3 profile (zero full-index cost)."""
        profile = self.get_active_profile(scope, encoder_fingerprint=encoder_fingerprint)
        if profile is None or self._sdk is None:
            q = np.asarray(query_vector, dtype=np.float32)
            qn = float(np.linalg.norm(q))
            if qn > 1e-12:
                q = q / qn
            cands = np.asarray(candidate_vectors, dtype=np.float32)
            cn = np.linalg.norm(cands, axis=1, keepdims=True)
            cands = cands / np.where(cn > 1e-12, cn, 1.0)
            scores = (cands @ q).astype(np.float32)
            order = np.argsort(-scores, kind="stable")
            return order, scores[order], {"applied": False, "scope": scope, "profile_id": None}

        order, scores = self._sdk.rerank_candidates_calibrated(
            query_vector,
            candidate_vectors,
            profile=profile,
            asymmetric_query_only=asymmetric_query_only,
        )
        return (
            order,
            scores,
            {
                "applied": True,
                "scope": scope,
                "profile_id": profile.profile_id,
                "strategy": profile.strategy,
                "rank": profile.rank,
                "scale": profile.scale,
                "effective_delta_sha256": profile.effective_delta_sha256,
            },
        )

    def rollback(self, scope: CalibrationScope = "rerank") -> dict[str, Any]:
        _, registry = self._require_sdk()
        restored = registry.rollback(scope)
        return {"scope": scope, "restored_profile_id": restored}

    def deactivate(self, scope: CalibrationScope = "rerank") -> dict[str, Any]:
        _, registry = self._require_sdk()
        registry.deactivate(scope)
        return {"scope": scope, "active_profile_id": None}

    def status(self, encoder_fingerprint: str | None = None) -> dict[str, Any]:
        if self._registry is None:
            return {"sdk_available": False, "active_scopes": {}, "saved_profiles": 0}
        scopes: tuple[CalibrationScope, ...] = (
            "rerank",
            "level_local",
            "level_global",
            "query_projection",
            "linear_layer",
        )
        active: dict[str, Any] = {}
        for scope in scopes:
            try:
                prof = self._registry.get_active(
                    scope, expected_encoder_fingerprint=encoder_fingerprint
                )
                if prof is not None:
                    active[scope] = {
                        "profile_id": prof.profile_id,
                        "strategy": prof.strategy,
                        "rank": prof.rank,
                        "scale": prof.scale,
                        "fingerprint_match": True,
                    }
            except ValueError as exc:
                active[scope] = {"fingerprint_match": False, "warning": str(exc)}
        return {
            "sdk_available": True,
            "registry_dir": str(self._registry_dir),
            "active_scopes": active,
            "saved_profiles": len(self._registry.list_profiles()),
        }

    def evaluate_headroom(
        self,
        base_correct: Sequence[bool | int],
        oracle_correct: Sequence[bool | int],
        *,
        cluster_ids: Sequence[str] | None = None,
        n_bootstrap: int = 1000,
    ) -> dict[str, Any]:
        sdk, _ = self._require_sdk()
        report = sdk.evaluate_headroom(
            base_correct,
            oracle_correct,
            cluster_ids=cluster_ids,
            n_bootstrap=n_bootstrap,
        )
        return dict(report.to_dict())

    def compare_four_arms(
        self,
        arm0_base: Sequence[bool | int],
        arm1_graph: Sequence[bool | int],
        arm2_calibrated: Sequence[bool | int],
        arm3_combined: Sequence[bool | int],
        *,
        cluster_ids: Sequence[str] | None = None,
        n_bootstrap: int = 1000,
    ) -> dict[str, Any]:
        sdk, _ = self._require_sdk()
        return dict(
            sdk.compare_four_arms(
                arm0_base,
                arm1_graph,
                arm2_calibrated,
                arm3_combined,
                cluster_ids=cluster_ids,
                n_bootstrap=n_bootstrap,
            )
        )

    # ==================== Complexity & Entropy-Gated Primitives (v0.3.0) ====================

    def get_complexity_sdk(self) -> Any | None:
        """Return loaded GeoEmerge-RAG calibration module when v0.3.0 complexity APIs exist."""
        if self._sdk is not None and hasattr(self._sdk, "evaluate_hop_step"):
            return self._sdk
        return None

    def compute_entropy_gated_weights(
        self,
        l0_scores: Sequence[float],
        l1_ppr_scores: Sequence[float],
        l3_cal_scores: Sequence[float],
        *,
        hops_executed: int = 0,
        bridges_connected: int = 0,
        ppr_entropy: float | None = None,
        l3_active: bool = False,
    ) -> dict[str, float]:
        """Delegate entropy-gated channel fusion weights to GeoEmerge-RAG v0.3.0 SDK."""
        sdk = self.get_complexity_sdk()
        if sdk is not None:
            return dict(
                sdk.compute_entropy_gated_weights(
                    l0_scores,
                    l1_ppr_scores,
                    l3_cal_scores,
                    hops_executed=hops_executed,
                    bridges_connected=bridges_connected,
                    ppr_entropy=ppr_entropy,
                    l3_active=l3_active,
                )
            )
        # Lightweight deterministic fallback when GeoEmerge-RAG SDK is not co-installed
        w_l0 = 1.0
        w_l1 = (1.1 + 0.35 * min(hops_executed, 4)) if l1_ppr_scores else 0.0
        w_l3 = (1.3 if hops_executed <= 1 else 0.85) if (l3_active and l3_cal_scores) else 0.0
        total = max(w_l0 + w_l1 + w_l3, 1e-9)
        return {
            "l0_weight": round(w_l0 / total, 4),
            "l1_weight": round(w_l1 / total, 4),
            "l3_weight": round(w_l3 / total, 4),
            "l0_entropy": 1.0,
            "l1_entropy": float(ppr_entropy) if ppr_entropy is not None else 1.0,
            "l3_entropy": 1.0,
        }
