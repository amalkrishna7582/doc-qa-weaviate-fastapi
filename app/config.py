import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # Inside Docker, use service DNS name; override in .env for host usage.
    weaviate_url: str = os.getenv("WEAVIATE_URL", "http://weaviate:8080")
    weaviate_api_key: str = os.getenv("WEAVIATE_API_KEY", "")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3")
    fallback_model: str = os.getenv("FALLBACK_MODEL", "sshleifer/tiny-gpt2")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chunk_size: int = _int("CHUNK_SIZE", 800)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 150)
    batch_size: int = _int("BATCH_SIZE", 32)
    port: int = _int("PORT", 8000)
    log_level: str = os.getenv("LOG_LEVEL", "info")
    max_upload_mb: int = _int("MAX_UPLOAD_MB", 20)
    allow_origins: str = os.getenv("ALLOW_ORIGINS", "*")
    cache_size: int = _int("CACHE_SIZE", 128)
    data_dir: str = os.getenv("DATA_DIR", "data/uploads")
    url_manifest: str = os.getenv("URL_MANIFEST", "data/urls.txt")
    request_timeout: float = _float("REQUEST_TIMEOUT", 30.0)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


settings = Settings()

