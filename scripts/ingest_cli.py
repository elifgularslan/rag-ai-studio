"""CLI utility to ingest one or more PDF files directly into ChromaDB."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.pipeline.rag_engine import RAGEngine, make_doc_id


async def ingest_files(
    pdf_paths: list[Path],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
) -> None:
    engine = RAGEngine(settings)
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            print(f"[ERROR] File not found: {pdf_path}")
            continue
        content = pdf_path.read_bytes()
        doc_id = make_doc_id(pdf_path.name, content)
        print(f"\n=== Ingesting: {pdf_path.name} (id={doc_id}) ===")
        async for event in engine.ingest_pdf_stream(
            pdf_path=pdf_path,
            filename=pdf_path.name,
            doc_id=doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
        ):
            stage = event.get("stage", "").upper()
            status = event.get("status", "")
            msg = event.get("message", "")
            print(f"  [{stage:10s}] ({status:7s}) {msg}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDF files into the RAG-AI Platform (Docling -> LangChain -> Qwen3-Embedding -> ChromaDB)."
    )
    parser.add_argument("pdfs", nargs="+", type=Path, help="Path(s) to PDF file(s) to ingest")
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--embedding-model", type=str, default=settings.embedding_model)
    args = parser.parse_args()

    asyncio.run(
        ingest_files(
            pdf_paths=args.pdfs,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_model=args.embedding_model,
        )
    )


if __name__ == "__main__":
    main()
