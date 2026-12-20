"""Stage 3: Dense vector embeddings via Ollama (qwen3-embedding)."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)


class OllamaEmbeddingError(RuntimeError):
    """Raised when Ollama embedding generation fails."""


class OllamaEmbedder:
    """Generates vector embeddings using a local Ollama server."""

    def __init__(self, base_url: str, default_model: str = "qwen3-embedding") -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    async def check_health(self) -> Dict[str, Any]:
        """Return Ollama connectivity and installed model names."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
                models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
                return {
                    "online": True,
                    "base_url": self.base_url,
                    "models": models,
                }
        except Exception as exc:
            return {
                "online": False,
                "base_url": self.base_url,
                "models": [],
                "error": str(exc),
            }

    async def embed_texts(
        self,
        texts: List[str],
        model: Optional[str] = None,
        batch_size: int = 16,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[List[float]]:
        """Embed a list of texts in batches using Ollama's /api/embed endpoint."""
        if not texts:
            return []

        target_model = model or self.default_model
        embeddings: List[List[float]] = []
        total = len(texts)

        async with httpx.AsyncClient(timeout=180.0) as client:
            for start in range(0, total, batch_size):
                batch = texts[start : start + batch_size]
                try:
                    resp = await client.post(
                        f"{self.base_url}/api/embed",
                        json={"model": target_model, "input": batch},
                    )
                    if resp.status_code == 404:
                        raise OllamaEmbeddingError(
                            f"Embedding model '{target_model}' not found in Ollama. "
                            f"Run `ollama pull {target_model}` in your terminal."
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    batch_vectors = data.get("embeddings")
                    if not batch_vectors or len(batch_vectors) != len(batch):
                        raise OllamaEmbeddingError(
                            f"Unexpected embedding response from Ollama for model '{target_model}'."
                        )
                    embeddings.extend(batch_vectors)
                except httpx.ConnectError as exc:
                    raise OllamaEmbeddingError(
                        f"Cannot connect to Ollama at {self.base_url}. "
                        "Make sure the Ollama server is running."
                    ) from exc
                except httpx.HTTPStatusError as exc:
                    detail = exc.response.text[:300] if exc.response is not None else str(exc)
                    raise OllamaEmbeddingError(
                        f"Ollama embedding request failed ({exc.response.status_code}): {detail}"
                    ) from exc

                if on_progress:
                    on_progress(min(start + len(batch), total), total)

        return embeddings

    async def embed_query(self, query: str, model: Optional[str] = None) -> List[float]:
        """Embed a single user query string."""
        vectors = await self.embed_texts([query], model=model, batch_size=1)
        return vectors[0]
