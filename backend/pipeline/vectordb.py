"""Stage 4: Persistent vector storage and similarity search using ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from backend.pipeline.chunker import DocumentChunk


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    distance: float
    metadata: Dict[str, Any]


class ChromaVectorStore:
    """Manages persistent document embeddings and cosine similarity search in ChromaDB."""

    def __init__(self, persist_dir: Path, collection_name: str = "rag_documents") -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> int:
        """Upsert chunks and their dense vectors into ChromaDB."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Search for the top-k most similar chunks by cosine similarity."""
        total_items = self._collection.count()
        if total_items == 0:
            return []

        where_filter = {"doc_id": doc_id} if doc_id else None
        n_results = min(max(1, top_k), total_items)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    score=round(similarity, 4),
                    distance=round(float(dist), 4),
                    metadata=meta or {},
                )
            )
        return retrieved

    def list_documents(self) -> List[Dict[str, Any]]:
        """Aggregate indexed documents and statistics from ChromaDB metadata."""
        if self._collection.count() == 0:
            return []

        all_items = self._collection.get(include=["metadatas"])
        metadatas = all_items.get("metadatas") or []

        grouped: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            doc_id = meta.get("doc_id", "unknown")
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "source": meta.get("source", doc_id),
                    "chunk_count": 0,
                    "total_chars": 0,
                    "token_estimate": 0,
                    "ingested_at": meta.get("ingested_at", ""),
                }
            grouped[doc_id]["chunk_count"] += 1
            grouped[doc_id]["total_chars"] += int(meta.get("char_count", 0))
            grouped[doc_id]["token_estimate"] += int(meta.get("token_estimate", 0))

        return sorted(
            grouped.values(),
            key=lambda item: item.get("ingested_at", ""),
            reverse=True,
        )

    def get_document_chunks(self, doc_id: str) -> List[Dict[str, Any]]:
        """Return all stored chunks for a specific document sorted by chunk index."""
        results = self._collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas"],
        )
        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []

        items = [
            {
                "chunk_id": cid,
                "text": text,
                "metadata": meta or {},
            }
            for cid, text, meta in zip(ids, docs, metas)
        ]
        items.sort(key=lambda item: int(item["metadata"].get("chunk_index", 0)))
        return items

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to a document from ChromaDB."""
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def clear_all(self) -> None:
        """Reset the collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return high-level vector store metrics."""
        docs = self.list_documents()
        return {
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "document_count": len(docs),
            "chunk_count": self._collection.count(),
        }
