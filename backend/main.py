"""FastAPI server for the RAG-AI Platform (SWE 307 Big Data Project 4)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import PROJECT_ROOT, settings
from backend.pipeline.rag_engine import RAGEngine, make_doc_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("rag-ai-platform")

app = FastAPI(
    title="RAG-AI Platform",
    description="Retrieval-Augmented Generation platform powered by IBM Docling, LangChain, Qwen3-Embedding, ChromaDB, and Ollama Llama 3.2.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine(settings)
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class ChatMessage(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    llm_model: Optional[str] = None
    embedding_model: Optional[str] = None
    doc_id: Optional[str] = None


def sse_event(payload: Dict[str, Any]) -> str:
    """Format a dictionary as a Server-Sent Events data frame."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/api/health")
async def get_health() -> Dict[str, Any]:
    """Return Ollama connectivity, installed models, ChromaDB stats, and defaults."""
    ollama_status = await engine.embedder.check_health()
    db_stats = engine.vectordb.get_stats()

    installed = ollama_status.get("models", [])
    has_llm = any(m == settings.llm_model or m.startswith(f"{settings.llm_model}:") for m in installed)
    has_embed = any(
        m == settings.embedding_model or m.startswith(f"{settings.embedding_model}:")
        for m in installed
    )

    return {
        "status": "ok",
        "ollama": {
            **ollama_status,
            "has_default_llm": has_llm,
            "has_default_embedding": has_embed,
        },
        "vectordb": db_stats,
        "defaults": {
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k,
            "temperature": settings.temperature,
        },
    }


@app.get("/api/documents")
async def list_documents() -> Dict[str, Any]:
    """List all indexed PDF documents in ChromaDB."""
    docs = engine.vectordb.list_documents()
    for doc in docs:
        doc["has_markdown"] = (settings.markdown_dir / f"{doc['doc_id']}.md").exists()
    return {
        "documents": docs,
        "stats": engine.vectordb.get_stats(),
    }


@app.get("/api/documents/{doc_id}/inspect")
async def inspect_document(doc_id: str) -> Dict[str, Any]:
    """Return the Docling-converted Markdown and all LangChain chunks for a document."""
    chunks = engine.vectordb.get_document_chunks(doc_id)
    markdown = engine.get_document_markdown(doc_id)
    if not chunks and markdown is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {
        "doc_id": doc_id,
        "source": chunks[0]["metadata"].get("source", doc_id) if chunks else doc_id,
        "markdown": markdown or "",
        "chunks": chunks,
        "chunk_count": len(chunks),
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> Dict[str, Any]:
    """Remove a document and all of its vectors from ChromaDB and disk."""
    removed = engine.delete_document_artifacts(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {
        "deleted": True,
        "doc_id": doc_id,
        "removed_chunks": removed,
        "stats": engine.vectordb.get_stats(),
    }


@app.post("/api/ingest")
async def ingest_pdf(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=settings.chunk_size),
    chunk_overlap: int = Form(default=settings.chunk_overlap),
    embedding_model: str = Form(default=settings.embedding_model),
) -> StreamingResponse:
    """Upload a PDF and stream live RAG ingestion pipeline progress via SSE."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF (.pdf) files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    doc_id = make_doc_id(file.filename, content)
    saved_pdf_path = settings.uploads_dir / f"{doc_id}.pdf"
    saved_pdf_path.write_bytes(content)

    async def event_stream():
        try:
            async for event in engine.ingest_pdf_stream(
                pdf_path=saved_pdf_path,
                filename=file.filename,
                doc_id=doc_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_model=embedding_model,
            ):
                yield sse_event(event)
        except Exception as exc:
            logger.exception("Ingestion failed for %s", file.filename)
            yield sse_event({"stage": "error", "status": "error", "message": str(exc)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/query")
async def query_rag(request: QueryRequest) -> StreamingResponse:
    """Stream retrieval results and Llama 3.2 RAG answer tokens via SSE."""
    if engine.vectordb.get_stats()["chunk_count"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Upload and ingest a PDF first.",
        )

    history_dicts = [{"role": m.role, "content": m.content} for m in request.history]

    async def event_stream():
        try:
            async for event in engine.query_stream(
                question=request.question,
                history=history_dicts,
                top_k=request.top_k,
                temperature=request.temperature,
                llm_model=request.llm_model,
                embedding_model=request.embedding_model,
                doc_id=request.doc_id,
            ):
                yield sse_event(event)
        except Exception as exc:
            logger.exception("Query failed")
            yield sse_event({"type": "error", "message": str(exc)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Mount frontend assets and serve SPA index
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_file))
