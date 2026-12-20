"""Stage 1: PDF to Markdown conversion using IBM Docling."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    markdown: str
    page_count: int
    char_count: int
    duration_ms: int
    markdown_path: Path


class DoclingConverter:
    """Converts PDF documents into structured Markdown using IBM Docling."""

    def __init__(self) -> None:
        self._converter: Optional[object] = None

    def _get_converter(self):
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            logger.info("Initializing IBM Docling DocumentConverter...")
            self._converter = DocumentConverter()
        return self._converter

    def convert_pdf_to_markdown(
        self,
        pdf_path: Path,
        output_markdown_path: Path,
    ) -> ConversionResult:
        """Convert a PDF file to Markdown and save it to disk."""
        start = time.perf_counter()
        converter = self._get_converter()
        result = converter.convert(str(pdf_path))
        markdown_text = result.document.export_to_markdown()

        page_count = 0
        try:
            if hasattr(result.document, "pages") and result.document.pages is not None:
                page_count = len(result.document.pages)
        except Exception:
            page_count = 0

        output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
        output_markdown_path.write_text(markdown_text, encoding="utf-8")

        duration_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "Converted %s (%d pages, %d chars) in %d ms",
            pdf_path.name,
            page_count,
            len(markdown_text),
            duration_ms,
        )

        return ConversionResult(
            markdown=markdown_text,
            page_count=page_count,
            char_count=len(markdown_text),
            duration_ms=duration_ms,
            markdown_path=output_markdown_path,
        )
