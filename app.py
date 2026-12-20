"""Entry point for running the RAG-AI Platform web server."""

import uvicorn
from backend.config import settings


def main() -> None:
    print(f"\n  RAG-AI Platform running at http://{settings.host}:{settings.port}")
    print(f"  Ollama Server : {settings.ollama_base_url}")
    print(f"  LLM Model     : {settings.llm_model}")
    print(f"  Embedding     : {settings.embedding_model}")
    print(f"  Vector DB     : ChromaDB ({settings.chroma_dir})\n")
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
