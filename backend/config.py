"""Application configuration loaded from environment variables and .env."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2"
    embedding_model: str = "qwen3-embedding"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval & Generation
    top_k: int = 5
    temperature: float = 0.2

    # Storage
    data_dir: str = "data"
    chroma_collection: str = "rag_documents"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def uploads_dir(self) -> Path:
        path = self.data_path / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def markdown_dir(self) -> Path:
        path = self.data_path / "markdown"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def chroma_dir(self) -> Path:
        path = self.data_path / "chroma_db"
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
