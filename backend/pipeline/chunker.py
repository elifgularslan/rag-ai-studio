"""Stage 2: Structure-aware Markdown chunking using LangChain."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]


class LangChainChunker:
    """Splits Markdown documents into semantically coherent overlapping chunks."""

    HEADERS_TO_SPLIT_ON = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]

    def chunk_markdown(
        self,
        markdown_text: str,
        doc_id: str,
        source_filename: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[DocumentChunk]:
        """Split Markdown by headers first, then recursively by character budget."""
        if not markdown_text.strip():
            return []

        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        header_docs = header_splitter.split_text(markdown_text)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(100, chunk_size),
            chunk_overlap=min(max(0, chunk_overlap), max(50, chunk_size // 2)),
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        split_docs = text_splitter.split_documents(header_docs)
        ingested_at = datetime.now(timezone.utc).isoformat()

        chunks: List[DocumentChunk] = []
        for idx, doc in enumerate(split_docs):
            content = doc.page_content.strip()
            if not content:
                continue

            section_parts = [
                doc.metadata.get(key, "").strip()
                for key in ("h1", "h2", "h3")
                if doc.metadata.get(key, "").strip()
            ]
            section = " > ".join(section_parts) if section_parts else "General"

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::chunk_{idx:04d}",
                    text=content,
                    metadata={
                        "doc_id": doc_id,
                        "source": source_filename,
                        "section": section,
                        "chunk_index": idx,
                        "char_count": len(content),
                        "token_estimate": max(1, math.ceil(len(content) / 4)),
                        "ingested_at": ingested_at,
                    },
                )
            )

        return chunks
