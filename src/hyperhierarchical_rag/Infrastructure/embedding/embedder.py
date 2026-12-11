"""Self-contained pluggable embedding providers with deterministic encoder fingerprints.

Zero dependency on LightRAG. Every embedder publishes a SHA-256 ``fingerprint``
bound to ``(provider, model, dimension)`` so SQLite vector storage and L3
GeoEmerge calibration profiles immediately detect index/model drift.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def compute_encoder_fingerprint(
    provider: str,
    model: str,
    dimension: int,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute canonical SHA-256 fingerprint matching GeoEmerge-RAG's identity format."""
    payload: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "dimension": int(dimension),
    }
    if extra:
        payload["extra"] = extra
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


@runtime_checkable
class IEmbedder(Protocol):
    """Protocol for async dense text embedders with identity fingerprinting."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def fingerprint(self) -> str: ...

    async def embed(self, texts: list[str], role: str = "document") -> np.ndarray: ...


class LocalHashEmbedder:
    """Zero-dependency offline bilingual feature-hashed dense embedder.

    Uses deterministic signed feature hashing over English words, character 3-grams,
    and CJK unigrams/bigrams, L2-normalized to unit length. Ideal for instant
    zero-config local startup, deterministic testing, and fallback when no external
    embedding service is configured.
    """

    def __init__(self, dimension: int = 256, model: str = "bilingual-hash-v2") -> None:
        self._dimension = dimension
        self._model = model
        self._fingerprint = compute_encoder_fingerprint("local", model, dimension)

    @property
    def provider(self) -> str:
        return "local"

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def _features(self, text: str) -> list[tuple[str, float]]:
        lowered = text.lower()
        feats: list[tuple[str, float]] = []
        for word in _WORD_RE.findall(lowered):
            feats.append((f"w:{word}", 2.0))
            if len(word) >= 4:
                for i in range(len(word) - 2):
                    feats.append((f"c3:{word[i : i + 3]}", 0.5))
        for span in _CJK_RE.findall(lowered):
            for ch in span:
                feats.append((f"zh1:{ch}", 1.0))
            for i in range(len(span) - 1):
                feats.append((f"zh2:{span[i : i + 2]}", 2.0))
        return feats

    def encode_sync(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            vec = mat[row_idx]
            for feat, weight in self._features(text):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self._dimension
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                vec[bucket] += sign * weight
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            else:
                vec[0] = 1.0
        return mat

    async def embed(self, texts: list[str], role: str = "document") -> np.ndarray:
        del role
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return self.encode_sync(texts)


class OllamaEmbedder:
    """Native async Ollama `/api/embed` client (no LightRAG dependency)."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        dimension: int = 768,
        timeout: float = 30.0,
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._dimension = dimension
        self._timeout = timeout
        self._fingerprint = compute_encoder_fingerprint("ollama", model, dimension)

    @property
    def provider(self) -> str:
        return "ollama"

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    async def embed(self, texts: list[str], role: str = "document") -> np.ndarray:
        del role
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        import aiohttp

        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self._timeout)) as session,
            session.post(
                f"{self._host}/api/embed",
                json={"model": self._model, "input": texts},
            ) as resp,
        ):
            resp.raise_for_status()
            payload = await resp.json()
        embeddings = payload.get("embeddings")
        if not embeddings:
            raise ValueError("Ollama /api/embed returned empty embeddings")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.where(norms > 1e-12, norms, 1.0)
        self._dimension = int(arr.shape[1])
        self._fingerprint = compute_encoder_fingerprint("ollama", self._model, self._dimension)
        return arr.astype(np.float32)


class OpenAIEmbedder:
    """Native async OpenAI embeddings client."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> None:
        self._model = model
        self._dimension = dimension
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._api_base = api_base or os.getenv("OPENAI_API_BASE")
        self._fingerprint = compute_encoder_fingerprint("openai", model, dimension)

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    async def embed(self, texts: list[str], role: str = "document") -> np.ndarray:
        del role
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self._api_key, base_url=self._api_base)
        resp = await client.embeddings.create(model=self._model, input=texts)
        arr = np.asarray([item.embedding for item in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        normalized = arr / np.where(norms > 1e-12, norms, 1.0)
        return np.asarray(normalized, dtype=np.float32)


def create_embedder(
    provider: str = "local",
    *,
    model: str | None = None,
    dimension: int = 256,
    ollama_host: str = "http://localhost:11434",
    api_key: str | None = None,
    api_base: str | None = None,
) -> IEmbedder:
    """Create a configured embedder; defaults to zero-dependency LocalHashEmbedder."""
    chosen = provider.lower().strip()
    if chosen == "ollama":
        return OllamaEmbedder(
            host=ollama_host,
            model=model or "nomic-embed-text",
            dimension=dimension or 768,
        )
    if chosen == "openai":
        if not (api_key or os.getenv("OPENAI_API_KEY")):
            logger.warning("OPENAI_API_KEY not set; falling back to LocalHashEmbedder")
            return LocalHashEmbedder(dimension=256)
        return OpenAIEmbedder(
            model=model or "text-embedding-3-small",
            dimension=dimension or 1536,
            api_key=api_key,
            api_base=api_base,
        )
    return LocalHashEmbedder(dimension=dimension or 256, model=model or "bilingual-hash-v2")
