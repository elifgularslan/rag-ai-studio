"""Smoke & unit tests for the RAG-AI Platform pipeline and FastAPI routes."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.pipeline.chunker import LangChainChunker
from backend.pipeline.vectordb import ChromaVectorStore


def test_langchain_chunker_preserves_sections() -> None:
    sample_md = """# Sakarya University Education Regulation

## Attendance Requirements
Students must attend at least 70% of theoretical courses and 80% of applied courses.

## Grading System
Passing grades range from AA to DD. Students with a GPA below 2.00 are placed on academic warning.
"""
    chunker = LangChainChunker()
    chunks = chunker.chunk_markdown(
        markdown_text=sample_md,
        doc_id="sau_reg_test",
        source_filename="SAU-EğitimÖğretimYönetmeliği.pdf",
        chunk_size=180,
        chunk_overlap=30,
    )
    assert len(chunks) >= 2
    assert all(c.metadata["doc_id"] == "sau_reg_test" for c in chunks)
    assert any("Attendance Requirements" in c.metadata["section"] for c in chunks)


def test_chromadb_upsert_query_delete() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_chroma_test_"))
    try:
        store = ChromaVectorStore(persist_dir=tmp_dir, collection_name="test_col")
        chunker = LangChainChunker()
        chunks = chunker.chunk_markdown(
            markdown_text="# Policy\n\nMinimum attendance is 70 percent.\n\n# Exams\n\nFinal exam weight is 60 percent.",
            doc_id="doc_1",
            source_filename="sample.pdf",
            chunk_size=120,
            chunk_overlap=20,
        )
        # Deterministic 4-dim toy embeddings
        embeddings = [[1.0, 0.0, 0.0, 0.0] if i == 0 else [0.0, 1.0, 0.0, 0.0] for i in range(len(chunks))]
        inserted = store.upsert_chunks(chunks, embeddings)
        assert inserted == len(chunks)

        hits = store.query([0.98, 0.02, 0.0, 0.0], top_k=1)
        assert len(hits) == 1
        assert hits[0].score > 0.9

        docs = store.list_documents()
        assert len(docs) == 1
        assert docs[0]["doc_id"] == "doc_1"

        removed = store.delete_document("doc_1")
        assert removed == len(chunks)
        assert store.get_stats()["chunk_count"] == 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "RAG-AI Studio" in res_index.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    payload = res_health.json()
    assert payload["status"] == "ok"
    assert payload["defaults"]["llm_model"] == "llama3.2"
    assert payload["defaults"]["embedding_model"] == "qwen3-embedding"

    res_docs = client.get("/api/documents")
    assert res_docs.status_code == 200
    assert "documents" in res_docs.json()


if __name__ == "__main__":
    test_langchain_chunker_preserves_sections()
    test_chromadb_upsert_query_delete()
    test_fastapi_endpoints()
    print("ALL TESTS PASSED!")
