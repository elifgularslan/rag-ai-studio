"""End-to-end RAG Engine orchestrating ingestion and retrieval-augmented generation."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from backend.config import Settings
from backend.pipeline.chunker import LangChainChunker
from backend.pipeline.converter import DoclingConverter
from backend.pipeline.embeddings import OllamaEmbedder
from backend.pipeline.llm import OllamaLLMClient
from backend.pipeline.vectordb import ChromaVectorStore


def make_doc_id(filename: str, content_bytes: bytes) -> str:
    """Create a deterministic, filesystem-safe document ID."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_").lower()
    if not stem:
        stem = "document"
    digest = hashlib.sha1(content_bytes).hexdigest()[:8]
    return f"{stem[:48]}_{digest}"


class RAGEngine:
    """Coordinates Docling, LangChain, Ollama qwen3-embedding, ChromaDB, and Llama3.2."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.converter = DoclingConverter()
        self.chunker = LangChainChunker()
        self.embedder = OllamaEmbedder(
            base_url=settings.ollama_base_url,
            default_model=settings.embedding_model,
        )
        self.vectordb = ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            collection_name=settings.chroma_collection,
        )
        self.llm = OllamaLLMClient(
            base_url=settings.ollama_base_url,
            default_model=settings.llm_model,
        )

    async def ingest_pdf_stream(
        self,
        pdf_path: Path,
        filename: str,
        doc_id: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        embedding_model: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run the full 4-stage ingestion pipeline and yield live status events."""
        c_size = chunk_size or self.settings.chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
        emb_model = embedding_model or self.settings.embedding_model
        total_start = time.perf_counter()

        # Stage 1: PDF -> Markdown via IBM Docling
        yield {
            "stage": "converting",
            "status": "running",
            "message": f"Converting '{filename}' to Markdown with IBM Docling...",
        }
        md_path = self.settings.markdown_dir / f"{doc_id}.md"
        conversion = await asyncio.to_thread(
            self.converter.convert_pdf_to_markdown,
            pdf_path,
            md_path,
        )
        yield {
            "stage": "converting",
            "status": "done",
            "message": (
                f"Converted {conversion.page_count or '?'} pages "
                f"({conversion.char_count:,} chars) in {conversion.duration_ms} ms"
            ),
            "metrics": {
                "pages": conversion.page_count,
                "chars": conversion.char_count,
                "duration_ms": conversion.duration_ms,
            },
        }

        # Stage 2: Markdown -> Chunks via LangChain
        yield {
            "stage": "chunking",
            "status": "running",
            "message": f"Splitting Markdown with LangChain (size={c_size}, overlap={c_overlap})...",
        }
        t_chunk = time.perf_counter()
        chunks = await asyncio.to_thread(
            self.chunker.chunk_markdown,
            conversion.markdown,
            doc_id,
            filename,
            c_size,
            c_overlap,
        )
        chunk_ms = int((time.perf_counter() - t_chunk) * 1000)

        if not chunks:
            raise ValueError("No text content could be extracted from this PDF.")

        yield {
            "stage": "chunking",
            "status": "done",
            "message": f"Created {len(chunks)} overlapping chunks in {chunk_ms} ms",
            "metrics": {"chunks": len(chunks), "duration_ms": chunk_ms},
        }

        # Stage 3: Chunks -> Dense Vectors via Ollama qwen3-embedding
        yield {
            "stage": "embedding",
            "status": "running",
            "message": f"Generating embeddings for {len(chunks)} chunks with '{emb_model}'...",
        }
        t_embed = time.perf_counter()
        embeddings = await self.embedder.embed_texts(
            [chunk.text for chunk in chunks],
            model=emb_model,
        )
        embed_ms = int((time.perf_counter() - t_embed) * 1000)
        dim = len(embeddings[0]) if embeddings else 0
        yield {
            "stage": "embedding",
            "status": "done",
            "message": f"Embedded {len(embeddings)} vectors ({dim}-dim) in {embed_ms} ms",
            "metrics": {
                "vectors": len(embeddings),
                "dimensions": dim,
                "duration_ms": embed_ms,
            },
        }

        # Stage 4: Vector Ingestion into ChromaDB
        yield {
            "stage": "indexing",
            "status": "running",
            "message": "Ingesting vectors and metadata into ChromaDB...",
        }
        t_index = time.perf_counter()
        # Replace previous version of the same document if re-ingested
        self.vectordb.delete_document(doc_id)
        stored = await asyncio.to_thread(
            self.vectordb.upsert_chunks,
            chunks,
            embeddings,
        )
        index_ms = int((time.perf_counter() - t_index) * 1000)
        total_ms = int((time.perf_counter() - total_start) * 1000)

        yield {
            "stage": "complete",
            "status": "done",
            "message": f"Successfully indexed '{filename}' ({stored} chunks) in {total_ms / 1000:.1f}s",
            "document": {
                "doc_id": doc_id,
                "source": filename,
                "chunk_count": stored,
                "page_count": conversion.page_count,
                "char_count": conversion.char_count,
                "embedding_dim": dim,
                "total_ms": total_ms,
            },
        }

    async def query_stream(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        llm_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run the query pipeline: embed -> ChromaDB retrieval -> Llama 3.2 streaming."""
        k = top_k or self.settings.top_k
        temp = temperature if temperature is not None else self.settings.temperature
        emb_model = embedding_model or self.settings.embedding_model
        gen_model = llm_model or self.settings.llm_model

        t0 = time.perf_counter()
        yield {"type": "stage", "stage": "embedding", "message": f"Embedding query with {emb_model}..."}
        query_vector = await self.embedder.embed_query(question, model=emb_model)
        embed_ms = int((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        yield {"type": "stage", "stage": "retrieval", "message": f"Searching ChromaDB (top-{k})..."}
        retrieved = await asyncio.to_thread(
            self.vectordb.query,
            query_vector,
            k,
            doc_id,
        )
        retrieval_ms = int((time.perf_counter() - t1) * 1000)

        sources_payload = [
            {
                "rank": idx,
                "chunk_id": chunk.chunk_id,
                "source": chunk.metadata.get("source", "Unknown"),
                "doc_id": chunk.metadata.get("doc_id", ""),
                "section": chunk.metadata.get("section", "General"),
                "chunk_index": chunk.metadata.get("chunk_index", 0),
                "score": chunk.score,
                "text": chunk.text,
            }
            for idx, chunk in enumerate(retrieved, start=1)
        ]
        yield {
            "type": "sources",
            "sources": sources_payload,
            "metrics": {"embed_ms": embed_ms, "retrieval_ms": retrieval_ms},
        }

        yield {"type": "stage", "stage": "generating", "message": f"Generating response with {gen_model}..."}
        t2 = time.perf_counter()
        token_count = 0
        async for token in self.llm.stream_answer(
            question=question,
            context_chunks=retrieved,
            history=history,
            model=gen_model,
            temperature=temp,
        ):
            token_count += 1
            yield {"type": "token", "token": token}

        gen_ms = int((time.perf_counter() - t2) * 1000)
        total_ms = int((time.perf_counter() - t0) * 1000)
        yield {
            "type": "done",
            "metrics": {
                "embed_ms": embed_ms,
                "retrieval_ms": retrieval_ms,
                "generation_ms": gen_ms,
                "total_ms": total_ms,
                "token_chunks": token_count,
                "llm_model": gen_model,
                "embedding_model": emb_model,
            },
        }

    def get_document_markdown(self, doc_id: str) -> Optional[str]:
        """Read the Docling-generated Markdown for a document."""
        md_path = self.settings.markdown_dir / f"{doc_id}.md"
        if md_path.exists():
            return md_path.read_text(encoding="utf-8")
        return None

    def delete_document_artifacts(self, doc_id: str) -> int:
        """Delete a document from ChromaDB and remove its cached Markdown/PDF files."""
        removed_chunks = self.vectordb.delete_document(doc_id)
        md_path = self.settings.markdown_dir / f"{doc_id}.md"
        if md_path.exists():
            md_path.unlink(missing_ok=True)
        for pdf_file in self.settings.uploads_dir.glob(f"{doc_id}*.pdf"):
            pdf_file.unlink(missing_ok=True)
        return removed_chunks
