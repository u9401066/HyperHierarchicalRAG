"""
SQLite Unified Repository (v2.0 - 4-Tier Cognitive Memory Store)

Single-file ACID/WAL SQLite persistence backing the complete HyperHierarchicalRAG
4-tier architecture with zero external database dependencies:

- L0 Episodic Memory: ``chunks`` + ``chunks_fts`` (FTS5 BM25 with CJK support) +
  ``chunk_vectors`` (float32 embeddings tagged with ``encoder_fingerprint``) +
  bi-temporal validity (``valid_from`` / ``valid_until``) + access salience.
- L1 Semantic Hypergraph Memory: dual-level (``LOCAL`` / ``GLOBAL``) ``nodes`` +
  n-ary ``edges`` + true multi-hop BFS & Personalized PageRank (PPR) spreading
  activation across the bipartite node-hyperedge incidence graph.
- L2 Working & Consolidated Memory: session-scoped ``memory_points`` with
  ``tier`` (``working`` / ``consolidated``), temporal conflict superseding,
  decay/pruning, and high-confidence promotion into L1 hyperedges.
- L3 Parametric Calibration: encoder fingerprint drift detection so calibration
  profiles and vector indices never silently diverge.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from hyperhierarchical_rag.Domain.entities import (
    ConsolidationReport,
    DynamicHopReport,
    HyperEdge,
    HypergraphPath,
    HyperNode,
    MemoryTier,
    NodeLevel,
    TieredMemoryPoint,
)
from hyperhierarchical_rag.Domain.repositories import IHypergraphRepository

logger = logging.getLogger(__name__)

_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed English + CJK text into lowercase words and CJK bigrams/unigrams."""
    lowered = text.lower()
    tokens: list[str] = _ASCII_WORD_RE.findall(lowered)
    for span in _CJK_SPAN_RE.findall(lowered):
        if len(span) == 1:
            tokens.append(span)
        else:
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
            # Also keep single chars for short queries
            if len(span) <= 4:
                tokens.extend(list(span))
    return tokens


def _fts_document(text: str) -> str:
    """Convert raw text into space-delimited bilingual tokens for SQLite FTS5."""
    return " ".join(tokenize_bilingual(text))


def _fts_query(query: str) -> str:
    """Build a safe OR-joined FTS5 MATCH expression from bilingual query tokens."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in tokenize_bilingual(query):
        cleaned = tok.replace('"', "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            terms.append(f'"{cleaned}"')
    return " OR ".join(terms[:32])


def _is_temporally_valid(
    valid_from: str | None,
    valid_until: str | None,
    as_of: str | None,
) -> bool:
    """Check whether a record is active at ISO timestamp ``as_of``."""
    if not as_of:
        return True
    if valid_from and as_of < valid_from:
        return False
    return not (valid_until and as_of > valid_until)


def _pack_vector(vector: list[float] | np.ndarray) -> tuple[bytes, int]:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = (arr / norm).astype(np.float32)
    return arr.tobytes(), int(arr.shape[0])


def _unpack_vector(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


class SQLiteUnifiedRepository(IHypergraphRepository):
    """Unified SQLite-based 4-tier cognitive memory repository (WAL + FTS5 + vectors)."""

    def __init__(self, db_path: str = "data/hyperhierarchical.db") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts_enabled = False
        self._init_db()
        logger.info(
            "SQLiteUnifiedRepository initialized at %s (WAL=on, FTS5=%s)",
            db_path,
            self._fts_enabled,
        )

    @contextmanager
    def _get_conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_column(
        self, cursor: sqlite3.Cursor, table: str, column: str, ddl_type: str
    ) -> None:
        existing = {row["name"] for row in cursor.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")  # nosec B608

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            cursor = conn.cursor()

            # 1. L0 Episodic Chunks
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT,
                    source_id TEXT,
                    start_char INTEGER DEFAULT 0,
                    end_char INTEGER DEFAULT 0,
                    valid_from TEXT,
                    valid_until TEXT,
                    access_count INTEGER DEFAULT 0,
                    last_accessed_at TEXT,
                    salience REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_column(cursor, "chunks", "start_char", "INTEGER DEFAULT 0")
            self._ensure_column(cursor, "chunks", "end_char", "INTEGER DEFAULT 0")
            self._ensure_column(cursor, "chunks", "valid_from", "TEXT")
            self._ensure_column(cursor, "chunks", "valid_until", "TEXT")
            self._ensure_column(cursor, "chunks", "access_count", "INTEGER DEFAULT 0")
            self._ensure_column(cursor, "chunks", "last_accessed_at", "TEXT")
            self._ensure_column(cursor, "chunks", "salience", "REAL DEFAULT 1.0")

            # L0 Dense Vectors (tagged with encoder_fingerprint to prevent silent drift)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id TEXT PRIMARY KEY,
                    vector BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    encoder_fingerprint TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
                )
            """)

            # L0 FTS5 BM25 virtual table
            try:
                cursor.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        tokenized_content
                    )
                """)
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
                logger.warning("SQLite FTS5 unavailable; falling back to Python BM25 scoring")

            # 2. L1 Semantic Nodes
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    level TEXT NOT NULL,
                    description TEXT,
                    source_id TEXT,
                    keywords TEXT,
                    metadata TEXT,
                    embedding BLOB,
                    encoder_fingerprint TEXT,
                    valid_from TEXT,
                    valid_until TEXT,
                    access_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_column(cursor, "nodes", "embedding", "BLOB")
            self._ensure_column(cursor, "nodes", "encoder_fingerprint", "TEXT")
            self._ensure_column(cursor, "nodes", "valid_from", "TEXT")
            self._ensure_column(cursor, "nodes", "valid_until", "TEXT")
            self._ensure_column(cursor, "nodes", "access_count", "INTEGER DEFAULT 0")

            # 3. L1 N-ary HyperEdges
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY,
                    node_ids TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    edge_type TEXT,
                    description TEXT,
                    metadata TEXT,
                    source_id TEXT,
                    evolve_count INTEGER DEFAULT 0,
                    valid_from TEXT,
                    valid_until TEXT,
                    confidence REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_column(cursor, "edges", "source_id", "TEXT")
            self._ensure_column(cursor, "edges", "evolve_count", "INTEGER DEFAULT 0")
            self._ensure_column(cursor, "edges", "valid_from", "TEXT")
            self._ensure_column(cursor, "edges", "valid_until", "TEXT")
            self._ensure_column(cursor, "edges", "confidence", "REAL DEFAULT 1.0")

            # 4. Keyword Index
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS keyword_index (
                    keyword TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    PRIMARY KEY (keyword, node_id),
                    FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
                )
            """)

            # 5. Bipartite Node-HyperEdge Incidence Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS node_edges (
                    node_id TEXT NOT NULL,
                    edge_id TEXT NOT NULL,
                    PRIMARY KEY (node_id, edge_id),
                    FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE,
                    FOREIGN KEY (edge_id) REFERENCES edges(id) ON DELETE CASCADE
                )
            """)

            # 6. L2 Working & Consolidated Memory Points
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memory_points (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    involved_objects TEXT NOT NULL,
                    description TEXT NOT NULL,
                    source_query TEXT,
                    session_id TEXT DEFAULT 'default',
                    tier TEXT DEFAULT 'working',
                    confidence REAL DEFAULT 1.0,
                    access_count INTEGER DEFAULT 1,
                    valid_from TEXT,
                    valid_until TEXT,
                    superseded_by INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_column(cursor, "memory_points", "session_id", "TEXT DEFAULT 'default'")
            self._ensure_column(cursor, "memory_points", "tier", "TEXT DEFAULT 'working'")
            self._ensure_column(cursor, "memory_points", "confidence", "REAL DEFAULT 1.0")
            self._ensure_column(cursor, "memory_points", "access_count", "INTEGER DEFAULT 1")
            self._ensure_column(cursor, "memory_points", "valid_from", "TEXT")
            self._ensure_column(cursor, "memory_points", "valid_until", "TEXT")
            self._ensure_column(cursor, "memory_points", "superseded_by", "INTEGER")
            self._ensure_column(cursor, "memory_points", "updated_at", "TEXT")

            # 7. Subquery History
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS subquery_history (
                    session_id TEXT PRIMARY KEY,
                    subqueries TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_nodes_level ON nodes(level)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name)")
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_keyword_index_keyword ON keyword_index(keyword)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_session_tier "
                "ON memory_points(session_id, tier)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_vectors_fp "
                "ON chunk_vectors(encoder_fingerprint)"
            )

    # ==================== L0 Episodic Chunk Operations ====================

    async def upsert_chunk(
        self,
        chunk_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        *,
        start_char: int = 0,
        end_char: int = 0,
        valid_from: str | None = None,
        valid_until: str | None = None,
        vector: list[float] | np.ndarray | None = None,
        encoder_fingerprint: str | None = None,
    ) -> None:
        """Persist an L0 episodic chunk with FTS5 indexing and optional dense vector."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO chunks
                (id, content, metadata, source_id, start_char, end_char, valid_from, valid_until)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    chunk_id,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    source_id,
                    start_char,
                    end_char or len(content),
                    valid_from,
                    valid_until,
                ),
            )
            if self._fts_enabled:
                cursor.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk_id,))
                cursor.execute(
                    "INSERT INTO chunks_fts (chunk_id, tokenized_content) VALUES (?, ?)",
                    (chunk_id, _fts_document(content)),
                )
            if vector is not None:
                blob, dim = _pack_vector(vector)
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO chunk_vectors
                    (chunk_id, vector, dim, encoder_fingerprint, updated_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                    (chunk_id, blob, dim, encoder_fingerprint or "unspecified"),
                )

    async def upsert_chunk_vector(
        self,
        chunk_id: str,
        vector: list[float] | np.ndarray,
        encoder_fingerprint: str,
    ) -> None:
        """Upsert a dense embedding vector for an existing chunk."""
        blob, dim = _pack_vector(vector)
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO chunk_vectors
                (chunk_id, vector, dim, encoder_fingerprint, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
                (chunk_id, blob, dim, encoder_fingerprint),
            )

    async def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            return self._row_to_chunk(row) if row else None

    async def get_chunks(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        with self._get_conn() as conn:
            placeholders = ",".join("?" * len(chunk_ids))
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})",  # nosec B608
                chunk_ids,
            ).fetchall()
            by_id = {r["id"]: self._row_to_chunk(r) for r in rows}
            return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def get_chunks_by_source(self, source_id: str) -> list[dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE source_id = ? ORDER BY start_char ASC",
                (source_id,),
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    async def record_chunk_access(self, chunk_ids: list[str]) -> None:
        """Increment episodic access counters & reinforce salience on recall."""
        if not chunk_ids:
            return
        now = _utc_now()
        with self._get_conn() as conn:
            for cid in chunk_ids:
                conn.execute(
                    """
                    UPDATE chunks
                    SET access_count = COALESCE(access_count, 0) + 1,
                        last_accessed_at = ?,
                        salience = MIN(2.0, COALESCE(salience, 1.0) + 0.05)
                    WHERE id = ?
                """,
                    (now, cid),
                )

    async def search_chunks_bm25(
        self,
        query: str,
        top_k: int = 20,
        *,
        as_of: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Lexical BM25 search over L0 chunks via SQLite FTS5 (with Python fallback)."""
        fts_expr = _fts_query(query)
        if not fts_expr:
            return []

        with self._get_conn() as conn:
            if self._fts_enabled:
                rows = conn.execute(
                    """
                    SELECT c.*, bm25(chunks_fts) AS raw_bm25
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.chunk_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY raw_bm25 ASC
                    LIMIT ?
                """,
                    (fts_expr, top_k * 3),
                ).fetchall()
                results: list[tuple[dict[str, Any], float]] = []
                for row in rows:
                    if not _is_temporally_valid(row["valid_from"], row["valid_until"], as_of):
                        continue
                    # SQLite bm25() returns negative scores where more negative = better match
                    score = 1.0 / (1.0 + max(0.0, float(row["raw_bm25"]) + 10.0) * 0.1)
                    if float(row["raw_bm25"]) < 0:
                        score = float(-row["raw_bm25"])
                    results.append((self._row_to_chunk(row), score))
                    if len(results) >= top_k:
                        break
                return results

            # Pure Python fallback if FTS5 is not compiled into sqlite3
            q_tokens = set(tokenize_bilingual(query))
            rows = conn.execute("SELECT * FROM chunks").fetchall()
            scored: list[tuple[dict[str, Any], float]] = []
            for row in rows:
                if not _is_temporally_valid(row["valid_from"], row["valid_until"], as_of):
                    continue
                doc_tokens = set(tokenize_bilingual(row["content"]))
                overlap = len(q_tokens & doc_tokens)
                if overlap > 0:
                    scored.append((self._row_to_chunk(row), overlap / max(len(q_tokens), 1)))
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[:top_k]

    async def search_chunks_dense(
        self,
        query_vector: list[float] | np.ndarray,
        top_k: int = 20,
        *,
        encoder_fingerprint: str | None = None,
        as_of: str | None = None,
    ) -> list[tuple[dict[str, Any], float, np.ndarray]]:
        """Exact cosine similarity search over L0 chunk vectors.

        Returns ``(chunk_dict, cosine_score, vector_fp32)`` triples so downstream L3
        calibration reranking can reuse vectors directly without extra I/O.
        """
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q = q / q_norm
        q_dim = int(q.shape[0])

        with self._get_conn() as conn:
            if encoder_fingerprint:
                rows = conn.execute(
                    """
                    SELECT c.*, v.vector, v.dim, v.encoder_fingerprint
                    FROM chunk_vectors v
                    JOIN chunks c ON c.id = v.chunk_id
                    WHERE v.dim = ? AND v.encoder_fingerprint = ?
                """,
                    (q_dim, encoder_fingerprint),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*, v.vector, v.dim, v.encoder_fingerprint
                    FROM chunk_vectors v
                    JOIN chunks c ON c.id = v.chunk_id
                    WHERE v.dim = ?
                """,
                    (q_dim,),
                ).fetchall()

        valid_rows: list[sqlite3.Row] = []
        vecs: list[np.ndarray] = []
        for row in rows:
            if not _is_temporally_valid(row["valid_from"], row["valid_until"], as_of):
                continue
            vec = _unpack_vector(row["vector"])
            if vec is not None and vec.shape[0] == q_dim:
                valid_rows.append(row)
                vecs.append(vec)

        if not vecs:
            return []

        mat = np.stack(vecs, axis=0)
        scores = mat @ q
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            (self._row_to_chunk(valid_rows[int(idx)]), float(scores[int(idx)]), vecs[int(idx)])
            for idx in order
        ]

    async def get_chunk_vectors(
        self,
        chunk_ids: list[str],
        *,
        encoder_fingerprint: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Fetch stored float32 vectors for a specific list of chunk IDs."""
        if not chunk_ids:
            return {}
        with self._get_conn() as conn:
            placeholders = ",".join("?" * len(chunk_ids))
            if encoder_fingerprint:
                rows = conn.execute(
                    f"SELECT chunk_id, vector FROM chunk_vectors "  # nosec B608
                    f"WHERE chunk_id IN ({placeholders}) AND encoder_fingerprint = ?",
                    [*chunk_ids, encoder_fingerprint],
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT chunk_id, vector FROM chunk_vectors WHERE chunk_id IN ({placeholders})",  # nosec B608
                    chunk_ids,
                ).fetchall()
        out: dict[str, np.ndarray] = {}
        for row in rows:
            vec = _unpack_vector(row["vector"])
            if vec is not None:
                out[row["chunk_id"]] = vec
        return out

    async def sample_chunk_vectors(
        self,
        limit: int = 32,
        *,
        encoder_fingerprint: str | None = None,
    ) -> np.ndarray | None:
        """Sample stored vectors to serve as a default L3 preservation anchor bank."""
        with self._get_conn() as conn:
            if encoder_fingerprint:
                rows = conn.execute(
                    "SELECT vector, dim FROM chunk_vectors "
                    "WHERE encoder_fingerprint = ? ORDER BY chunk_id ASC LIMIT ?",
                    (encoder_fingerprint, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT vector, dim FROM chunk_vectors ORDER BY chunk_id ASC LIMIT ?",
                    (limit,),
                ).fetchall()
        vecs = [v for r in rows if (v := _unpack_vector(r["vector"])) is not None]
        if not vecs:
            return None
        dim = vecs[0].shape[0]
        aligned = [v for v in vecs if v.shape[0] == dim]
        return np.stack(aligned, axis=0) if aligned else None

    async def count_stale_vectors(self, expected_fingerprint: str) -> dict[str, int]:
        """Detect vectors whose encoder_fingerprint differs from the active encoder."""
        with self._get_conn() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0])
            matching = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunk_vectors WHERE encoder_fingerprint = ?",
                    (expected_fingerprint,),
                ).fetchone()[0]
            )
            chunks_total = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        return {
            "total_chunks": chunks_total,
            "indexed_vectors": total,
            "matching_vectors": matching,
            "stale_vectors": total - matching,
            "missing_vectors": max(0, chunks_total - total),
        }

    async def delete_by_source_id(self, source_id: str) -> dict[str, int]:
        """Cascade-delete a document's chunks, vectors, FTS entries, and exclusive graph items."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            chunk_rows = cursor.execute(
                "SELECT id FROM chunks WHERE source_id = ?", (source_id,)
            ).fetchall()
            chunk_ids = [r["id"] for r in chunk_rows]
            for cid in chunk_ids:
                cursor.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (cid,))
                if self._fts_enabled:
                    cursor.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            cursor.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
            deleted_chunks = cursor.rowcount

            edge_rows = cursor.execute(
                "SELECT id FROM edges WHERE source_id = ?", (source_id,)
            ).fetchall()
            for row in edge_rows:
                cursor.execute("DELETE FROM node_edges WHERE edge_id = ?", (row["id"],))
            cursor.execute("DELETE FROM edges WHERE source_id = ?", (source_id,))
            deleted_edges = cursor.rowcount

            node_rows = cursor.execute(
                "SELECT id FROM nodes WHERE source_id = ?", (source_id,)
            ).fetchall()
            for row in node_rows:
                cursor.execute("DELETE FROM keyword_index WHERE node_id = ?", (row["id"],))
                cursor.execute("DELETE FROM node_edges WHERE node_id = ?", (row["id"],))
            cursor.execute("DELETE FROM nodes WHERE source_id = ?", (source_id,))
            deleted_nodes = cursor.rowcount

        return {
            "deleted_chunks": deleted_chunks,
            "deleted_edges": deleted_edges,
            "deleted_nodes": deleted_nodes,
        }

    # ==================== L1 Semantic Hypergraph Operations ====================

    async def get_node(self, node_id: str) -> HyperNode | None:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
            return self._row_to_node(row) if row else None

    async def get_node_by_name(self, name: str) -> HyperNode | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM nodes WHERE LOWER(name) = LOWER(?) LIMIT 1", (name.strip(),)
            ).fetchone()
            return self._row_to_node(row) if row else None

    async def delete_node(self, node_id: str) -> bool:
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM keyword_index WHERE node_id = ?", (node_id,))
            cursor.execute("DELETE FROM node_edges WHERE node_id = ?", (node_id,))
            cursor.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
            return bool(cursor.rowcount > 0)

    async def has_node(self, node_id: str) -> bool:
        with self._get_conn() as conn:
            row = conn.execute("SELECT 1 FROM nodes WHERE id = ?", (node_id,)).fetchone()
            return row is not None

    async def get_nodes(self, node_ids: list[str]) -> list[HyperNode]:
        if not node_ids:
            return []
        with self._get_conn() as conn:
            placeholders = ",".join("?" * len(node_ids))
            rows = conn.execute(
                f"SELECT * FROM nodes WHERE id IN ({placeholders})",  # nosec B608
                node_ids,
            ).fetchall()
            return [self._row_to_node(row) for row in rows]

    async def list_all_nodes(
        self, level: NodeLevel | None = None, limit: int = 500
    ) -> list[HyperNode]:
        with self._get_conn() as conn:
            if level:
                rows = conn.execute(
                    "SELECT * FROM nodes WHERE level = ? ORDER BY updated_at DESC LIMIT ?",
                    (level.value, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM nodes ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_node(r) for r in rows]

    async def list_all_edges(self, limit: int = 1000) -> list[HyperEdge]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM edges ORDER BY weight DESC, updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_edge(r) for r in rows]

    async def upsert_node(self, node: HyperNode) -> HyperNode:
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM keyword_index WHERE node_id = ?", (node.id,))

            keywords = list(node.keywords) if node.keywords else []
            # Ensure entity name tokens are searchable via keyword_index too
            index_terms = {kw.lower() for kw in keywords if kw.strip()}
            index_terms.add(node.name.strip().lower())
            index_terms.update(tokenize_bilingual(node.name))

            emb_blob: bytes | None = None
            if node.embedding:
                emb_blob, _ = _pack_vector(node.embedding)

            cursor.execute(
                """
                INSERT OR REPLACE INTO nodes
                (id, name, level, description, source_id, keywords, metadata,
                 embedding, encoder_fingerprint, valid_from, valid_until, access_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
                (
                    node.id,
                    node.name,
                    node.level.value if isinstance(node.level, NodeLevel) else node.level,
                    node.description,
                    node.source_id,
                    json.dumps(keywords, ensure_ascii=False),
                    "{}",
                    emb_blob,
                    node.encoder_fingerprint,
                    node.valid_from,
                    node.valid_until,
                    node.access_count,
                ),
            )

            for term in index_terms:
                cursor.execute(
                    "INSERT OR IGNORE INTO keyword_index (keyword, node_id) VALUES (?, ?)",
                    (term, node.id),
                )
        return node

    async def merge_nodes(self, source_ids: list[str], target_name: str) -> HyperNode | None:
        """Merge multiple entity nodes into one canonical node, re-pointing all hyperedges."""
        nodes = await self.get_nodes(source_ids)
        if not nodes:
            return None
        merged_keywords: list[str] = []
        descriptions: list[str] = []
        source_doc: str | None = None
        level = NodeLevel.LOCAL
        for n in nodes:
            if n.level == NodeLevel.GLOBAL:
                level = NodeLevel.GLOBAL
            if n.description and n.description not in descriptions:
                descriptions.append(n.description)
            for kw in n.keywords:
                if kw not in merged_keywords:
                    merged_keywords.append(kw)
            if not source_doc and n.source_id:
                source_doc = n.source_id

        target = HyperNode(
            name=target_name,
            description=" | ".join(descriptions),
            level=level,
            keywords=merged_keywords,
            source_id=source_doc,
        )
        await self.upsert_node(target)

        # Re-point edges referencing any merged source node
        old_id_set = {n.id for n in nodes if n.id != target.id}
        for old_id in old_id_set:
            edges = await self.get_edges_for_node(old_id)
            for edge in edges:
                new_members = (edge.node_ids - old_id_set) | {target.id}
                edge.node_ids = new_members
                await self.upsert_edge(edge)
            await self.delete_node(old_id)
        return target

    async def find_by_keywords(
        self, keywords: list[str], level: NodeLevel | None = None
    ) -> list[HyperNode]:
        if not keywords:
            return []
        terms: list[str] = []
        for kw in keywords:
            lowered = kw.strip().lower()
            if lowered:
                terms.append(lowered)
                terms.extend(tokenize_bilingual(lowered))
        unique_terms = list(dict.fromkeys(terms))
        if not unique_terms:
            return []
        with self._get_conn() as conn:
            placeholders = ",".join("?" * len(unique_terms))
            if level:
                rows = conn.execute(
                    f"SELECT DISTINCT n.* FROM nodes n "  # nosec B608
                    f"JOIN keyword_index ki ON n.id = ki.node_id "
                    f"WHERE ki.keyword IN ({placeholders}) AND n.level = ?",
                    [*unique_terms, level.value],
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT DISTINCT n.* FROM nodes n "  # nosec B608
                    f"JOIN keyword_index ki ON n.id = ki.node_id "
                    f"WHERE ki.keyword IN ({placeholders})",
                    unique_terms,
                ).fetchall()
            return [self._row_to_node(row) for row in rows]

    async def search_nodes_dense(
        self,
        query_vector: list[float] | np.ndarray,
        top_k: int = 10,
        *,
        level: NodeLevel | None = None,
        encoder_fingerprint: str | None = None,
    ) -> list[tuple[HyperNode, float]]:
        """Semantic vector search over L1 hypergraph nodes (LOCAL / GLOBAL)."""
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q = q / q_norm
        q_dim = int(q.shape[0])

        with self._get_conn() as conn:
            sql = "SELECT * FROM nodes WHERE embedding IS NOT NULL"
            params: list[Any] = []
            if level is not None:
                sql += " AND level = ?"
                params.append(level.value)
            if encoder_fingerprint:
                sql += " AND (encoder_fingerprint = ? OR encoder_fingerprint IS NULL)"
                params.append(encoder_fingerprint)
            rows = conn.execute(sql, params).fetchall()

        scored_nodes: list[HyperNode] = []
        vecs: list[np.ndarray] = []
        for row in rows:
            vec = _unpack_vector(row["embedding"])
            if vec is not None and vec.shape[0] == q_dim:
                scored_nodes.append(self._row_to_node(row))
                vecs.append(vec)
        if not vecs:
            return []
        mat = np.stack(vecs, axis=0)
        sims = mat @ q
        order = np.argsort(-sims, kind="stable")[:top_k]
        return [(scored_nodes[int(i)], float(sims[int(i)])) for i in order]

    # ==================== L1 Edge Operations ====================

    async def get_edge(self, edge_id: str) -> HyperEdge | None:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM edges WHERE id = ?", (edge_id,)).fetchone()
            return self._row_to_edge(row) if row else None

    async def delete_edge(self, edge_id: str) -> bool:
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM node_edges WHERE edge_id = ?", (edge_id,))
            cursor.execute("DELETE FROM edges WHERE id = ?", (edge_id,))
            return bool(cursor.rowcount > 0)

    async def get_hyperedge(self, node_ids: list[str]) -> HyperEdge | None:
        if not node_ids:
            return None
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT e.* FROM edges e
                JOIN node_edges ne ON e.id = ne.edge_id
                WHERE ne.node_id = ?
            """,
                (node_ids[0],),
            ).fetchall()
            target_set = set(node_ids)
            for row in rows:
                edge = self._row_to_edge(row)
                if edge.node_ids == target_set:
                    return edge
        return None

    async def upsert_edge(self, edge: HyperEdge) -> HyperEdge:
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM node_edges WHERE edge_id = ?", (edge.id,))
            node_ids = sorted(edge.node_ids) if edge.node_ids else []
            cursor.execute(
                """
                INSERT OR REPLACE INTO edges
                (id, node_ids, weight, edge_type, description, metadata,
                 source_id, evolve_count, valid_from, valid_until, confidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
                (
                    edge.id,
                    json.dumps(node_ids, ensure_ascii=False),
                    edge.weight,
                    edge.relation,
                    edge.context,
                    "{}",
                    edge.source_id,
                    edge.evolve_count,
                    edge.valid_from,
                    edge.valid_until,
                    edge.confidence,
                ),
            )
            for node_id in node_ids:
                cursor.execute(
                    "INSERT OR IGNORE INTO node_edges (node_id, edge_id) VALUES (?, ?)",
                    (node_id, edge.id),
                )
        return edge

    async def get_edges_for_node(self, node_id: str) -> list[HyperEdge]:
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT e.* FROM edges e
                JOIN node_edges ne ON e.id = ne.edge_id
                WHERE ne.node_id = ?
            """,
                (node_id,),
            ).fetchall()
            return [self._row_to_edge(row) for row in rows]

    # ==================== True Multi-Hop Hypergraph BFS + PPR ====================

    async def find_connected_nodes(self, node_id: str, max_hops: int = 2) -> list[HyperNode]:
        visited: set[str] = {node_id}
        frontier: set[str] = {node_id}
        for _ in range(max_hops):
            if not frontier:
                break
            next_frontier: set[str] = set()
            with self._get_conn() as conn:
                for current_id in frontier:
                    rows = conn.execute(
                        """
                        SELECT DISTINCT ne2.node_id FROM node_edges ne1
                        JOIN node_edges ne2 ON ne1.edge_id = ne2.edge_id
                        WHERE ne1.node_id = ? AND ne2.node_id != ?
                    """,
                        (current_id, current_id),
                    ).fetchall()
                    for row in rows:
                        cid = row[0]
                        if cid not in visited:
                            visited.add(cid)
                            next_frontier.add(cid)
            frontier = next_frontier
        visited.discard(node_id)
        return await self.get_nodes(list(visited))

    async def expand_hypergraph_multihop(
        self,
        seed_weights: dict[str, float],
        *,
        max_hops: int = 2,
        damping: float = 0.85,
        ppr_iterations: int = 12,
        top_k_paths: int = 15,
        as_of: str | None = None,
    ) -> tuple[list[HypergraphPath], dict[str, float], set[str]]:
        """True multi-hop BFS + Personalized PageRank (PPR) on the L1 n-ary hypergraph.

        Unlike v0.6's 1-hop-capped expansion, this traverses across *disjoint* hyperedges
        up to ``max_hops`` hops away, computes HippoRAG-style bipartite PPR scores over
        nodes & hyperedges, and collects linked chunk/source IDs for evidence fusion.

        Returns:
            ``(paths, node_ppr_scores, discovered_source_ids)``
        """
        if not seed_weights:
            return [], {}, set()

        with self._get_conn() as conn:
            node_rows = conn.execute("SELECT * FROM nodes").fetchall()
            edge_rows = conn.execute("SELECT * FROM edges").fetchall()

        nodes_by_id = {
            r["id"]: self._row_to_node(r)
            for r in node_rows
            if _is_temporally_valid(r["valid_from"], r["valid_until"], as_of)
        }
        edges_by_id = {
            r["id"]: self._row_to_edge(r)
            for r in edge_rows
            if _is_temporally_valid(r["valid_from"], r["valid_until"], as_of)
        }

        # Build bipartite adjacency: node -> [edge_ids], edge -> [valid node_ids]
        node_to_edges: dict[str, list[str]] = {}
        edge_to_nodes: dict[str, list[str]] = {}
        for eid, edge in edges_by_id.items():
            members = [nid for nid in edge.node_ids if nid in nodes_by_id]
            if len(members) < 2:
                continue
            edge_to_nodes[eid] = members
            for nid in members:
                node_to_edges.setdefault(nid, []).append(eid)

        valid_seeds = {nid: max(w, 1e-4) for nid, w in seed_weights.items() if nid in nodes_by_id}
        if not valid_seeds:
            return [], {}, set()

        # 1. Personalized PageRank (PPR) over the bipartite hypergraph incidence
        total_seed = sum(valid_seeds.values())
        teleport = {nid: w / total_seed for nid, w in valid_seeds.items()}
        ppr: dict[str, float] = dict(teleport)

        for _ in range(ppr_iterations):
            # Step A: Node -> HyperEdge mass propagation (weighted by edge.weight)
            edge_mass: dict[str, float] = {}
            for nid, score in ppr.items():
                inc = node_to_edges.get(nid)
                if not inc:
                    continue
                total_w = sum(max(edges_by_id[eid].weight, 0.05) for eid in inc)
                for eid in inc:
                    share = score * (max(edges_by_id[eid].weight, 0.05) / total_w)
                    edge_mass[eid] = edge_mass.get(eid, 0.0) + share

            # Step B: HyperEdge -> Member Node propagation
            next_ppr: dict[str, float] = {
                nid: (1.0 - damping) * t_w for nid, t_w in teleport.items()
            }
            for eid, mass in edge_mass.items():
                members = edge_to_nodes.get(eid, [])
                if not members:
                    continue
                per_node = damping * mass / len(members)
                for nid in members:
                    next_ppr[nid] = next_ppr.get(nid, 0.0) + per_node
            ppr = next_ppr

        # 2. Multi-hop shortest-path BFS across disjoint hyperedges (true hop-by-hop tracking)
        # Queue stores (current_node_id, seed_node_id, hops, path_node_names, via_relations)
        queue: deque[tuple[str, str, int, list[str], list[str]]] = deque()
        best_hop: dict[str, int] = {}
        for seed_id in valid_seeds:
            seed_name = nodes_by_id[seed_id].name
            best_hop[seed_id] = 0
            queue.append((seed_id, seed_id, 0, [seed_name], []))

        discovered_paths: dict[str, HypergraphPath] = {}
        discovered_sources: set[str] = set()
        for sid in valid_seeds:
            src = nodes_by_id[sid].source_id
            if src:
                discovered_sources.add(src)

        while queue:
            curr_id, origin_id, hop, path_names, via_rels = queue.popleft()
            if hop >= max_hops:
                continue
            for eid in node_to_edges.get(curr_id, []):
                edge = edges_by_id[eid]
                if edge.source_id:
                    discovered_sources.add(edge.source_id)
                rel_label = edge.relation or "related_to"
                for nbr_id in edge_to_nodes.get(eid, []):
                    if nbr_id == curr_id:
                        continue
                    next_hop = hop + 1
                    if nbr_id in best_hop and best_hop[nbr_id] <= next_hop:
                        continue
                    best_hop[nbr_id] = next_hop
                    nbr_node = nodes_by_id[nbr_id]
                    if nbr_node.source_id:
                        discovered_sources.add(nbr_node.source_id)
                    new_path = [*path_names, nbr_node.name]
                    new_rels = [*via_rels, rel_label]
                    if nbr_id not in valid_seeds:
                        discovered_paths[nbr_id] = HypergraphPath(
                            seed_entity=nodes_by_id[origin_id].name,
                            target_entity=nbr_node.name,
                            hops=next_hop,
                            ppr_score=float(ppr.get(nbr_id, 0.0)),
                            via_relations=new_rels,
                            path_nodes=new_path,
                            level=nbr_node.level.value,
                        )
                    queue.append((nbr_id, origin_id, next_hop, new_path, new_rels))

        ranked_paths = sorted(
            discovered_paths.values(),
            key=lambda p: (p.ppr_score, -p.hops),
            reverse=True,
        )[:top_k_paths]

        return ranked_paths, ppr, discovered_sources

    async def expand_hypergraph_adaptive(
        self,
        seed_weights: dict[str, float],
        *,
        query_vector: np.ndarray | None = None,
        initial_l0_scores: list[float] | None = None,
        safety_max_hops: int = 6,
        damping: float = 0.85,
        top_k_paths: int = 20,
        as_of: str | None = None,
        complexity_sdk: Any | None = None,
    ) -> tuple[list[HypergraphPath], dict[str, float], set[str], DynamicHopReport]:
        """Complexity-driven dynamic multi-hop expansion over the L1 n-ary hypergraph.

        Replaces static hop budgets with data-driven stopping & frontier control:
        1. Direct-hit early stop when L0 scores are sharply concentrated and no
           disconnected multi-seed bridge is needed.
        2. Hub-penalized structure-semantic joint flow pruning (adaptive beam width
           shrinks automatically when local branching complexity explodes).
        3. Incremental hop-by-hop bipartite PPR + diffusion entropy + subspace
           novelty / spectral effective-rank gain + seed-bridge tracking.
        """
        if not seed_weights:
            empty_report = DynamicHopReport(
                policy="adaptive",
                hops_executed=0,
                safety_max_hops=safety_max_hops,
                stop_reason="no_seeds",
            )
            return [], {}, set(), empty_report

        with self._get_conn() as conn:
            node_rows = conn.execute("SELECT * FROM nodes").fetchall()
            edge_rows = conn.execute("SELECT * FROM edges").fetchall()

        nodes_by_id = {
            r["id"]: self._row_to_node(r)
            for r in node_rows
            if _is_temporally_valid(r["valid_from"], r["valid_until"], as_of)
        }
        edges_by_id = {
            r["id"]: self._row_to_edge(r)
            for r in edge_rows
            if _is_temporally_valid(r["valid_from"], r["valid_until"], as_of)
        }

        node_to_edges: dict[str, list[str]] = {}
        edge_to_nodes: dict[str, list[str]] = {}
        for eid, edge in edges_by_id.items():
            members = [nid for nid in edge.node_ids if nid in nodes_by_id]
            if len(members) < 2:
                continue
            edge_to_nodes[eid] = members
            for nid in members:
                node_to_edges.setdefault(nid, []).append(eid)

        valid_seeds = {nid: max(w, 1e-4) for nid, w in seed_weights.items() if nid in nodes_by_id}
        if not valid_seeds:
            empty_report = DynamicHopReport(
                policy="adaptive",
                hops_executed=0,
                safety_max_hops=safety_max_hops,
                stop_reason="no_valid_seeds",
            )
            return [], {}, set(), empty_report

        # Resolve complexity policy from GeoEmerge-RAG v0.3.0 SDK when available
        policy = (
            complexity_sdk.AdaptiveHopPolicy(safety_max_hops=max(1, safety_max_hops))
            if complexity_sdk is not None and hasattr(complexity_sdk, "AdaptiveHopPolicy")
            else None
        )

        # Union-Find to track whether distinct top-confidence query seeds have been bridged
        ranked_seed_ids = sorted(valid_seeds, key=lambda sid: valid_seeds[sid], reverse=True)
        # Only track bridge objectives among high-confidence primary seeds (top 4)
        primary_seeds = ranked_seed_ids[:4]
        parent: dict[str, str] = {sid: sid for sid in primary_seeds}
        node_owner: dict[str, str] = {sid: sid for sid in primary_seeds}

        def _uf_find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _uf_union(a: str, b: str) -> bool:
            ra, rb = _uf_find(a), _uf_find(b)
            if ra == rb:
                return False
            parent[rb] = ra
            return True

        # Check if any primary seeds are already directly linked at hop 0
        for sid in primary_seeds:
            for eid in node_to_edges.get(sid, []):
                for member in edge_to_nodes.get(eid, []):
                    if member in parent and member != sid:
                        _uf_union(sid, member)

        def _disconnected_components() -> int:
            if len(primary_seeds) <= 1:
                return 0
            return max(0, len({_uf_find(s) for s in primary_seeds}) - 1)

        initial_disconnected = _disconnected_components()

        # Normalize query vector for semantic frontier scoring
        q_vec: np.ndarray | None = None
        if query_vector is not None:
            qv = np.asarray(query_vector, dtype=np.float64).reshape(-1)
            qn = float(np.linalg.norm(qv))
            if qn > 1e-12:
                q_vec = qv / qn

        # Check direct-hit early stop (Hop 0) when L0 already has sharp confidence & no bridge gap
        initial_entropy = 1.0
        top1_margin = 0.0
        if complexity_sdk is not None and hasattr(complexity_sdk, "should_early_stop_direct_hit"):
            early_stop, init_diag = complexity_sdk.should_early_stop_direct_hit(
                initial_l0_scores,
                disconnected_seed_pairs=initial_disconnected,
                policy=policy,
            )
            initial_entropy = float(init_diag.get("initial_entropy", 1.0))
            top1_margin = float(init_diag.get("top1_margin", 0.0))
        else:
            early_stop = False

        total_seed = sum(valid_seeds.values())
        teleport = {nid: w / total_seed for nid, w in valid_seeds.items()}
        ppr: dict[str, float] = dict(teleport)

        discovered_sources: set[str] = set()
        for sid in valid_seeds:
            src = nodes_by_id[sid].source_id
            if src:
                discovered_sources.add(src)

        if early_stop:
            report = DynamicHopReport(
                policy="adaptive",
                hops_executed=0,
                safety_max_hops=safety_max_hops,
                stop_reason="direct_hit_early_stop",
                initial_entropy=initial_entropy,
                top1_margin=top1_margin,
                final_ppr_entropy=0.0,
                bridges_connected=0,
                steps=[],
            )
            return [], ppr, discovered_sources, report

        # Node embedding cache (unit FP64 vectors)
        node_vecs: dict[str, np.ndarray] = {}
        for nid, node in nodes_by_id.items():
            if node.embedding:
                arr = np.asarray(node.embedding, dtype=np.float64).reshape(-1)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-12:
                    node_vecs[nid] = arr / norm

        visited: set[str] = set(valid_seeds.keys())
        frontier: dict[str, tuple[str, list[str], list[str]]] = {
            sid: (sid, [nodes_by_id[sid].name], []) for sid in valid_seeds
        }
        discovered_paths: dict[str, HypergraphPath] = {}
        steps_trace: list[dict[str, Any]] = []
        total_bridges = 0
        hops_executed = 0
        stop_reason = "frontier_exhausted"
        final_ppr_entropy = 0.0

        def _ppr_entropy(dist: dict[str, float]) -> float:
            vals = list(dist.values())
            if complexity_sdk is not None and hasattr(complexity_sdk, "normalized_shannon_entropy"):
                return float(
                    complexity_sdk.normalized_shannon_entropy(vals, already_probabilities=True)
                )
            if len(vals) <= 1:
                return 0.0
            arr = np.clip(np.asarray(vals, dtype=np.float64), 0.0, None)
            s = float(np.sum(arr))
            if s <= 1e-15:
                return 1.0
            p = arr / s
            nz = p[p > 1e-15]
            return float(-np.sum(nz * np.log(nz)) / np.log(len(vals)))

        hub_exp = policy.hub_degree_exponent if policy is not None else 0.55
        align_w = policy.query_alignment_weight if policy is not None else 0.65

        for hop in range(1, max(1, safety_max_hops) + 1):
            # 1. Collect all unvisited neighbors from current frontier (and detect bridge touches)
            raw_candidates: dict[str, tuple[str, list[str], list[str], float, bool]] = {}
            bridges_this_hop = 0
            for curr_id, (origin_id, path_names, via_rels) in frontier.items():
                curr_owner = node_owner.get(curr_id)
                for eid in node_to_edges.get(curr_id, []):
                    edge = edges_by_id[eid]
                    rel_label = edge.relation or "related_to"
                    for nbr_id in edge_to_nodes.get(eid, []):
                        if nbr_id == curr_id:
                            continue
                        # Check if touching a node owned by another seed component bridges seeds!
                        nbr_owner = node_owner.get(nbr_id)
                        bridged = False
                        if curr_owner is not None and nbr_owner is not None:
                            if _uf_union(curr_owner, nbr_owner):
                                bridges_this_hop += 1
                                bridged = True
                        elif curr_owner is not None and nbr_id not in node_owner:
                            node_owner[nbr_id] = curr_owner

                        if nbr_id in visited:
                            continue

                        nbr_node = nodes_by_id[nbr_id]
                        cand_path = [*path_names, nbr_node.name]
                        cand_rels = [*via_rels, rel_label]
                        prev = raw_candidates.get(nbr_id)
                        if prev is None or edge.weight > prev[3] or (bridged and not prev[4]):
                            raw_candidates[nbr_id] = (
                                origin_id,
                                cand_path,
                                cand_rels,
                                edge.weight,
                                bridged,
                            )

            if not raw_candidates:
                if bridges_this_hop > 0:
                    hops_executed = hop
                    total_bridges += bridges_this_hop
                    stop_reason = (
                        "bridge_completed"
                        if _disconnected_components() == 0
                        else "frontier_exhausted"
                    )
                    steps_trace.append(
                        {
                            "hop": hop,
                            "raw_frontier_size": 0,
                            "kept_frontier_size": 0,
                            "branching_factor": 0.0,
                            "ppr_entropy": round(final_ppr_entropy, 4),
                            "ppr_l1_shift": 0.0,
                            "novelty_gain": 0.0,
                            "effective_rank_delta": 0.0,
                            "mean_query_alignment": 0.0,
                            "marginal_utility": 0.0,
                            "disconnected_seed_pairs": _disconnected_components(),
                            "bridges_connected_this_hop": bridges_this_hop,
                            "decision": "stop",
                            "reason": stop_reason,
                        }
                    )
                else:
                    stop_reason = "frontier_exhausted"
                break

            hops_executed = hop
            prev_ppr = dict(ppr)
            active_nodes = visited | set(raw_candidates.keys())

            # 2. Incremental bipartite PPR over the active explored subgraph
            for _ in range(4):
                edge_mass: dict[str, float] = {}
                for nid, score in ppr.items():
                    if nid not in active_nodes:
                        continue
                    inc = [
                        eid
                        for eid in node_to_edges.get(nid, [])
                        if any(m in active_nodes for m in edge_to_nodes.get(eid, []))
                    ]
                    if not inc:
                        continue
                    total_w = sum(max(edges_by_id[eid].weight, 0.05) for eid in inc)
                    for eid in inc:
                        share = score * (max(edges_by_id[eid].weight, 0.05) / total_w)
                        edge_mass[eid] = edge_mass.get(eid, 0.0) + share

                next_ppr: dict[str, float] = {
                    nid: (1.0 - damping) * t_w for nid, t_w in teleport.items()
                }
                for eid, mass in edge_mass.items():
                    members = [m for m in edge_to_nodes.get(eid, []) if m in active_nodes]
                    if not members:
                        continue
                    per_node = damping * mass / len(members)
                    for nid in members:
                        next_ppr[nid] = next_ppr.get(nid, 0.0) + per_node
                ppr = next_ppr

            all_ppr_keys = set(prev_ppr.keys()) | set(ppr.keys())
            ppr_l1_shift = float(sum(abs(ppr.get(k, 0.0) - prev_ppr.get(k, 0.0)) for k in all_ppr_keys))
            final_ppr_entropy = _ppr_entropy(ppr)

            # 3. Hub-penalized structure-semantic joint flow scoring + adaptive beam pruning
            branching_factor = len(raw_candidates) / float(max(len(frontier), 1))
            if complexity_sdk is not None and hasattr(complexity_sdk, "adaptive_beam_width"):
                beam = int(complexity_sdk.adaptive_beam_width(branching_factor, policy))
            else:
                beam = max(3, int(round(12 / (1.0 + 0.5 * max(0.0, branching_factor - 1.5)))))

            scored_cands: list[tuple[float, float, str]] = []
            for nid, (_, _, _, edge_w, bridged) in raw_candidates.items():
                deg = max(len(node_to_edges.get(nid, [])), 1)
                ppr_mass = float(ppr.get(nid, 1e-4))
                # Degree penalty suppresses generic super-hub explosion
                structural = (ppr_mass * max(edge_w, 0.1)) / (deg**hub_exp)
                nvec = node_vecs.get(nid)
                if q_vec is not None and nvec is not None and nvec.shape == q_vec.shape:
                    q_align = float(np.dot(q_vec, nvec))
                else:
                    q_align = 0.15
                bridge_bonus = 1.0 if bridged else (0.6 if deg <= 2 else 0.2)
                flow = structural * (
                    align_w * max(0.05, q_align + 0.25) + (1.0 - align_w) * bridge_bonus
                )
                scored_cands.append((flow, q_align, nid))

            scored_cands.sort(key=lambda item: item[0], reverse=True)
            # Always keep bridge nodes plus top-beam highest-flow nodes
            kept_ids: list[str] = []
            seen_kept: set[str] = set()
            for _, _, nid in scored_cands:
                if raw_candidates[nid][4] and nid not in seen_kept:
                    kept_ids.append(nid)
                    seen_kept.add(nid)
            for _, _, nid in scored_cands:
                if len(kept_ids) >= beam:
                    break
                if nid not in seen_kept:
                    kept_ids.append(nid)
                    seen_kept.add(nid)

            align_by_id = {nid: qa for _, qa, nid in scored_cands}
            mean_q_align = (
                float(np.mean([align_by_id[nid] for nid in kept_ids])) if kept_ids else 0.0
            )

            # 4. Marginal semantic novelty & spectral effective-rank gain on kept frontier
            visited_emb_list = [node_vecs[nid] for nid in visited if nid in node_vecs]
            frontier_emb_list = [node_vecs[nid] for nid in kept_ids if nid in node_vecs]
            if (
                complexity_sdk is not None
                and hasattr(complexity_sdk, "subspace_novelty_gain")
                and frontier_emb_list
            ):
                nov = complexity_sdk.subspace_novelty_gain(
                    np.stack(visited_emb_list, axis=0) if visited_emb_list else None,
                    np.stack(frontier_emb_list, axis=0),
                )
                novelty_gain = float(nov["mean_novelty"])
                eff_rank_delta = float(nov["effective_rank_delta"])
            else:
                novelty_gain = 0.25 if kept_ids else 0.0
                eff_rank_delta = 0.15 if kept_ids else 0.0

            # Commit kept frontier nodes to visited set, discovered paths & evidence sources
            next_frontier: dict[str, tuple[str, list[str], list[str]]] = {}
            for nid in kept_ids:
                origin_id, cand_path, cand_rels, _, _ = raw_candidates[nid]
                visited.add(nid)
                next_frontier[nid] = (origin_id, cand_path, cand_rels)
                nbr_node = nodes_by_id[nid]
                if nbr_node.source_id:
                    discovered_sources.add(nbr_node.source_id)
                for eid in node_to_edges.get(nid, []):
                    esrc = edges_by_id[eid].source_id
                    if esrc:
                        discovered_sources.add(esrc)
                if nid not in valid_seeds:
                    discovered_paths[nid] = HypergraphPath(
                        seed_entity=nodes_by_id[origin_id].name,
                        target_entity=nbr_node.name,
                        hops=hop,
                        ppr_score=float(ppr.get(nid, 0.0)),
                        via_relations=cand_rels,
                        path_nodes=cand_path,
                        level=nbr_node.level.value,
                    )

            # Check if newly committed frontier nodes directly connect two distinct seed components
            for nid in kept_ids:
                own_a = node_owner.get(nid)
                if own_a is None:
                    continue
                for eid in node_to_edges.get(nid, []):
                    for other_id in edge_to_nodes.get(eid, []):
                        if other_id == nid or other_id not in visited:
                            continue
                        own_b = node_owner.get(other_id)
                        if own_b is not None and _uf_union(own_a, own_b):
                            bridges_this_hop += 1

            total_bridges += bridges_this_hop
            remaining_disconnected = _disconnected_components()

            # Check whether kept frontier still has unvisited outgoing neighbors
            has_next = any(
                nbr not in visited
                for nid in next_frontier
                for eid in node_to_edges.get(nid, [])
                for nbr in edge_to_nodes.get(eid, [])
            )

            # 5. Evaluate complexity-driven continue/stop rule via GeoEmerge-RAG v0.3.0 SDK
            if complexity_sdk is not None and hasattr(complexity_sdk, "evaluate_hop_step"):
                diag = complexity_sdk.evaluate_hop_step(
                    hop=hop,
                    raw_frontier_size=len(raw_candidates),
                    kept_frontier_size=len(kept_ids),
                    prev_frontier_size=len(frontier),
                    ppr_entropy=final_ppr_entropy,
                    ppr_l1_shift=ppr_l1_shift,
                    novelty_gain=novelty_gain,
                    effective_rank_delta=eff_rank_delta,
                    mean_query_alignment=mean_q_align,
                    disconnected_seed_pairs=remaining_disconnected,
                    bridges_connected_this_hop=bridges_this_hop,
                    has_next_candidates=has_next,
                    policy=policy,
                )
                steps_trace.append(diag.to_dict())
                decision = diag.decision
                stop_reason = diag.reason
            else:
                decision = "continue" if (has_next and hop < safety_max_hops) else "stop"
                stop_reason = "safety_max_hops_reached" if hop >= safety_max_hops else "frontier_exhausted"
                steps_trace.append(
                    {
                        "hop": hop,
                        "raw_frontier_size": len(raw_candidates),
                        "kept_frontier_size": len(kept_ids),
                        "branching_factor": round(branching_factor, 4),
                        "ppr_entropy": round(final_ppr_entropy, 4),
                        "ppr_l1_shift": round(ppr_l1_shift, 4),
                        "decision": decision,
                        "reason": stop_reason,
                    }
                )

            frontier = next_frontier
            if decision == "stop":
                break

        # Refresh final PPR scores on discovered paths
        for nid, path_obj in discovered_paths.items():
            path_obj.ppr_score = float(ppr.get(nid, path_obj.ppr_score))

        ranked_paths = sorted(
            discovered_paths.values(),
            key=lambda p: (p.ppr_score, -p.hops),
            reverse=True,
        )[:top_k_paths]

        report = DynamicHopReport(
            policy="adaptive",
            hops_executed=hops_executed,
            safety_max_hops=safety_max_hops,
            stop_reason=stop_reason,
            initial_entropy=initial_entropy,
            top1_margin=top1_margin,
            final_ppr_entropy=final_ppr_entropy,
            bridges_connected=total_bridges,
            steps=steps_trace,
        )
        return ranked_paths, ppr, discovered_sources, report

    # ==================== L2 Working & Consolidated Memory Operations ====================

    async def save_memory_point(
        self,
        involved_objects: list[str],
        description: str,
        source_query: str | None = None,
        *,
        session_id: str = "default",
        tier: MemoryTier = "working",
        confidence: float = 1.0,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> int:
        now = _utc_now()
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO memory_points
                (involved_objects, description, source_query, session_id, tier,
                 confidence, access_count, valid_from, valid_until, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
                (
                    json.dumps(involved_objects, ensure_ascii=False),
                    description,
                    source_query,
                    session_id,
                    tier,
                    confidence,
                    valid_from or now,
                    valid_until,
                    now,
                ),
            )
            return cursor.lastrowid or 0

    async def delete_memory_point(self, memory_id: int) -> bool:
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memory_points WHERE id = ?", (memory_id,))
            return bool(cursor.rowcount > 0)

    async def load_all_memory_points(self) -> list[dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM memory_points ORDER BY created_at ASC").fetchall()
            return [self._row_to_memory_point(r).to_dict() for r in rows]

    async def query_memory_points(
        self,
        *,
        session_id: str | None = None,
        include_consolidated: bool = True,
        as_of: str | None = None,
        include_superseded: bool = False,
        limit: int = 100,
    ) -> list[TieredMemoryPoint]:
        """Query L2 memories scoped by session + global consolidated memories & temporal validity."""
        with self._get_conn() as conn:
            sql = "SELECT * FROM memory_points WHERE 1=1"
            params: list[Any] = []
            if not include_superseded:
                sql += " AND superseded_by IS NULL"
            if session_id is not None:
                if include_consolidated:
                    sql += " AND (session_id = ? OR tier = 'consolidated')"
                    params.append(session_id)
                else:
                    sql += " AND session_id = ?"
                    params.append(session_id)
            sql += " ORDER BY tier DESC, confidence DESC, id DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()

        out: list[TieredMemoryPoint] = []
        for row in rows:
            mp = self._row_to_memory_point(row)
            if _is_temporally_valid(mp.valid_from, mp.valid_until, as_of):
                out.append(mp)
        return out

    async def clear_memory_points(self, session_id: str | None = None) -> None:
        with self._get_conn() as conn:
            if session_id is None:
                conn.execute("DELETE FROM memory_points")
            else:
                conn.execute("DELETE FROM memory_points WHERE session_id = ?", (session_id,))

    async def consolidate_memories(
        self,
        *,
        session_id: str | None = None,
        decay_rate: float = 0.05,
        prune_threshold: float = 0.2,
        promote_confidence: float = 0.75,
        promote_to_l1: bool = True,
    ) -> ConsolidationReport:
        """Run L2 -> L1 memory consolidation (dedupe, conflict superseding, decay, prune, promote).

        Addresses the multi-layer memory gap:
        1. Merges near-duplicate memories sharing the same entity set & high token Jaccard (>=0.6).
        2. Marks temporal conflicts (same entity set with a distinct newer assertion) by setting
           ``superseded_by`` and ``valid_until`` on the older memory.
        3. Applies time decay to ``working`` memories and prunes entries below ``prune_threshold``.
        4. Promotes high-confidence multi-entity memories to ``tier = 'consolidated'`` and
           materializes them as n-ary L1 ``HyperEdge``s.
        """
        now = _utc_now()
        memories = await self.query_memory_points(
            session_id=session_id,
            include_consolidated=session_id is None,
            include_superseded=False,
            limit=2000,
        )
        # Sort oldest -> newest so newer entries supersede older ones deterministically
        memories.sort(key=lambda m: m.id)

        merged_dups = 0
        superseded = 0
        decayed = 0
        pruned = 0
        promoted = 0

        by_object_key: dict[tuple[str, ...], list[TieredMemoryPoint]] = {}
        deleted_ids: set[int] = set()
        superseded_ids: set[int] = set()

        with self._get_conn() as conn:
            for mem in memories:
                obj_key = tuple(sorted({o.strip().lower() for o in mem.involved_objects if o.strip()}))
                if not obj_key:
                    continue
                prior_list = by_object_key.setdefault(obj_key, [])
                toks_new = set(tokenize_bilingual(mem.description))
                matched_dup = False
                for prev in list(prior_list):
                    if prev.id in deleted_ids or prev.id in superseded_ids:
                        continue
                    toks_prev = set(tokenize_bilingual(prev.description))
                    union = len(toks_new | toks_prev)
                    jaccard = (len(toks_new & toks_prev) / union) if union else 1.0
                    if jaccard >= 0.6:
                        # Merge duplicate into the newer memory, reinforcing confidence & access
                        new_conf = min(1.0, max(prev.confidence, mem.confidence) + 0.1)
                        new_acc = prev.access_count + mem.access_count
                        mem.confidence = new_conf
                        mem.access_count = new_acc
                        conn.execute(
                            "UPDATE memory_points SET confidence = ?, access_count = ?, updated_at = ? "
                            "WHERE id = ?",
                            (new_conf, new_acc, now, mem.id),
                        )
                        conn.execute("DELETE FROM memory_points WHERE id = ?", (prev.id,))
                        deleted_ids.add(prev.id)
                        merged_dups += 1
                        matched_dup = True
                    else:
                        # Same entities, distinct newer statement -> bi-temporal superseding
                        conn.execute(
                            "UPDATE memory_points SET superseded_by = ?, valid_until = ?, updated_at = ? "
                            "WHERE id = ?",
                            (mem.id, now, now, prev.id),
                        )
                        superseded_ids.add(prev.id)
                        superseded += 1
                prior_list.append(mem)
                if matched_dup:
                    continue

            # Decay working memories & prune weak ones; promote strong n-ary memories
            promote_candidates: list[TieredMemoryPoint] = []
            for mem in memories:
                if mem.id in deleted_ids or mem.id in superseded_ids:
                    continue
                if mem.tier == "working":
                    if mem.confidence >= promote_confidence and len(mem.involved_objects) >= 2:
                        conn.execute(
                            "UPDATE memory_points SET tier = 'consolidated', updated_at = ? WHERE id = ?",
                            (now, mem.id),
                        )
                        mem.tier = "consolidated"
                        promote_candidates.append(mem)
                    elif decay_rate > 0.0:
                        new_conf = max(0.0, mem.confidence - decay_rate)
                        if new_conf < prune_threshold:
                            conn.execute("DELETE FROM memory_points WHERE id = ?", (mem.id,))
                            pruned += 1
                        else:
                            conn.execute(
                                "UPDATE memory_points SET confidence = ?, updated_at = ? WHERE id = ?",
                                (new_conf, now, mem.id),
                            )
                            decayed += 1

        # Materialize promoted memories into L1 Semantic Hypergraph
        if promote_to_l1:
            for mem in promote_candidates:
                node_ids: set[str] = set()
                for obj in mem.involved_objects:
                    clean_name = obj.strip()
                    if not clean_name:
                        continue
                    node = await self.get_node_by_name(clean_name)
                    if node is None:
                        node = HyperNode(
                            name=clean_name,
                            description=f"Promoted from L2 memory #{mem.id}",
                            level=NodeLevel.LOCAL,
                            keywords=tokenize_bilingual(clean_name),
                            source_id=f"l2_memory:{mem.id}",
                        )
                        await self.upsert_node(node)
                    node_ids.add(node.id)
                if len(node_ids) >= 2:
                    existing_edge = await self.get_hyperedge(sorted(node_ids))
                    if existing_edge is not None:
                        existing_edge.evolve(new_context=mem.description, weight_delta=0.1)
                        await self.upsert_edge(existing_edge)
                    else:
                        edge = HyperEdge(
                            node_ids=node_ids,
                            relation="consolidated_memory",
                            weight=min(1.0, mem.confidence),
                            context=mem.description,
                            evolve_count=1,
                            source_id=f"l2_memory:{mem.id}",
                            valid_from=mem.valid_from,
                            valid_until=mem.valid_until,
                            confidence=mem.confidence,
                        )
                        await self.upsert_edge(edge)
                    promoted += 1

        return ConsolidationReport(
            session_id=session_id,
            scanned=len(memories),
            merged_duplicates=merged_dups,
            superseded_conflicts=superseded,
            decayed=decayed,
            pruned=pruned,
            promoted_to_l1=promoted,
        )

    # ==================== Subquery History & System Operations ====================

    async def save_subquery_history(self, session_id: str, subqueries: list[str]) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO subquery_history (session_id, subqueries)
                VALUES (?, ?)
            """,
                (session_id, json.dumps(subqueries, ensure_ascii=False)),
            )

    async def load_subquery_history(self, session_id: str) -> list[str]:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT subqueries FROM subquery_history WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row:
                result = json.loads(row["subqueries"])
                if isinstance(result, list):
                    return [str(q) for q in result]
            return []

    async def clear_all(self) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM keyword_index")
            conn.execute("DELETE FROM node_edges")
            conn.execute("DELETE FROM edges")
            conn.execute("DELETE FROM nodes")
            conn.execute("DELETE FROM chunk_vectors")
            if self._fts_enabled:
                conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM memory_points")
            conn.execute("DELETE FROM subquery_history")

    async def get_stats(self) -> dict[str, Any]:
        with self._get_conn() as conn:
            c = conn.cursor()
            nodes = int(c.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
            local_nodes = int(
                c.execute("SELECT COUNT(*) FROM nodes WHERE level = 'local'").fetchone()[0]
            )
            global_nodes = int(
                c.execute("SELECT COUNT(*) FROM nodes WHERE level = 'global'").fetchone()[0]
            )
            edges = int(c.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
            chunks = int(c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            vectors = int(c.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0])
            working_mem = int(
                c.execute(
                    "SELECT COUNT(*) FROM memory_points WHERE tier = 'working' AND superseded_by IS NULL"
                ).fetchone()[0]
            )
            consolidated_mem = int(
                c.execute(
                    "SELECT COUNT(*) FROM memory_points WHERE tier = 'consolidated' AND superseded_by IS NULL"
                ).fetchone()[0]
            )
            total_mem = int(c.execute("SELECT COUNT(*) FROM memory_points").fetchone()[0])
            return {
                "nodes": nodes,
                "local_nodes": local_nodes,
                "global_nodes": global_nodes,
                "edges": edges,
                "chunks": chunks,
                "chunk_vectors": vectors,
                "memory_points": total_mem,
                "working_memories": working_mem,
                "consolidated_memories": consolidated_mem,
                "fts5_enabled": self._fts_enabled,
            }

    # ==================== Row Converters ====================

    def _row_to_chunk(self, row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": row["id"],
            "content": row["content"],
            "metadata": json.loads(row["metadata"] or "{}"),
            "source_id": row["source_id"],
            "start_char": row["start_char"] if "start_char" in keys else 0,
            "end_char": row["end_char"] if "end_char" in keys else len(row["content"]),
            "valid_from": row["valid_from"] if "valid_from" in keys else None,
            "valid_until": row["valid_until"] if "valid_until" in keys else None,
            "access_count": row["access_count"] if "access_count" in keys else 0,
            "salience": row["salience"] if "salience" in keys else 1.0,
        }

    def _row_to_node(self, row: sqlite3.Row) -> HyperNode:
        keys = set(row.keys())
        emb_vec = _unpack_vector(row["embedding"]) if "embedding" in keys else None
        return HyperNode(
            id=row["id"],
            name=row["name"],
            level=NodeLevel(row["level"])
            if row["level"] in [e.value for e in NodeLevel]
            else NodeLevel.LOCAL,
            description=row["description"] or "",
            source_id=row["source_id"] or "",
            keywords=json.loads(row["keywords"] or "[]"),
            embedding=emb_vec.tolist() if emb_vec is not None else None,
            encoder_fingerprint=row["encoder_fingerprint"] if "encoder_fingerprint" in keys else None,
            valid_from=row["valid_from"] if "valid_from" in keys else None,
            valid_until=row["valid_until"] if "valid_until" in keys else None,
            access_count=int(row["access_count"] or 0) if "access_count" in keys else 0,
        )

    def _row_to_edge(self, row: sqlite3.Row) -> HyperEdge:
        keys = set(row.keys())
        return HyperEdge(
            id=row["id"],
            node_ids=set(json.loads(row["node_ids"])),
            weight=float(row["weight"] if row["weight"] is not None else 1.0),
            relation=row["edge_type"] or "",
            context=row["description"] or "",
            evolve_count=int(row["evolve_count"] or 0) if "evolve_count" in keys else 0,
            source_id=row["source_id"] if "source_id" in keys else None,
            valid_from=row["valid_from"] if "valid_from" in keys else None,
            valid_until=row["valid_until"] if "valid_until" in keys else None,
            confidence=float(row["confidence"] if "confidence" in keys and row["confidence"] is not None else 1.0),
        )

    def _row_to_memory_point(self, row: sqlite3.Row) -> TieredMemoryPoint:
        keys = set(row.keys())
        raw_tier = row["tier"] if "tier" in keys and row["tier"] else "working"
        tier: MemoryTier = "consolidated" if raw_tier == "consolidated" else "working"
        return TieredMemoryPoint(
            id=int(row["id"]),
            involved_objects=json.loads(row["involved_objects"]),
            description=row["description"],
            source_query=row["source_query"],
            session_id=str(row["session_id"]) if "session_id" in keys and row["session_id"] else "default",
            tier=tier,
            confidence=float(row["confidence"] if "confidence" in keys and row["confidence"] is not None else 1.0),
            access_count=int(row["access_count"] or 1) if "access_count" in keys else 1,
            valid_from=row["valid_from"] if "valid_from" in keys else None,
            valid_until=row["valid_until"] if "valid_until" in keys else None,
            superseded_by=row["superseded_by"] if "superseded_by" in keys else None,
            created_at=row["created_at"] if "created_at" in keys else None,
            updated_at=row["updated_at"] if "updated_at" in keys else None,
        )
