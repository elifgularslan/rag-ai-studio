"""Stage 5: Grounded RAG response generation via Ollama (Llama 3.2)."""

from __future__ import annotations

import json
from typing import AsyncGenerator, Dict, List, Optional

import httpx

from backend.pipeline.vectordb import RetrievedChunk


SYSTEM_PROMPT = """You are an accurate, helpful Retrieval-Augmented Generation (RAG) assistant.
Answer the user's question using ONLY the provided context excerpts retrieved from the indexed PDF documents.

Rules:
1. Ground every factual claim in the provided context and cite sources inline using bracketed numbers like [1], [2].
2. If the context does not contain enough information to answer the question, clearly state what is missing rather than fabricating details.
3. Respond in the same language as the user's question (English or Turkish).
4. Structure your answer cleanly using short paragraphs, bullet points, or tables when helpful."""


class OllamaLLMError(RuntimeError):
    """Raised when Ollama chat generation fails."""


class OllamaLLMClient:
    """Streams RAG responses from a local Ollama server."""

    def __init__(self, base_url: str, default_model: str = "llama3.2") -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    @staticmethod
    def build_context_block(chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into numbered context excerpts."""
        if not chunks:
            return "No relevant document excerpts were found in the vector database."

        parts: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            source = chunk.metadata.get("source", "Unknown document")
            section = chunk.metadata.get("section", "General")
            parts.append(
                f"[{idx}] Source: {source} | Section: {section} | Relevance: {chunk.score:.2%}\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)

    async def stream_answer(
        self,
        question: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[str, None]:
        """Stream answer tokens from Ollama /api/chat."""
        target_model = model or self.default_model
        context_block = self.build_context_block(context_chunks)

        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if history:
            for turn in history[-6:]:
                role = turn.get("role")
                content = turn.get("content", "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        user_prompt = (
            f"### Retrieved Context\n{context_block}\n\n"
            f"### User Question\n{question}\n\n"
            "Provide a clear, well-cited answer based on the retrieved context above."
        )
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json=payload,
                ) as response:
                    if response.status_code == 404:
                        raise OllamaLLMError(
                            f"LLM model '{target_model}' not found in Ollama. "
                            f"Run `ollama pull {target_model}` in your terminal."
                        )
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if "error" in data:
                            raise OllamaLLMError(str(data["error"]))
                        token = data.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if data.get("done"):
                            break
        except httpx.ConnectError as exc:
            raise OllamaLLMError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure the Ollama server is running."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaLLMError(
                f"Ollama chat request failed ({exc.response.status_code})."
            ) from exc
