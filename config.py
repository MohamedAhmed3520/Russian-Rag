from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

_MISSING = object()


def _get(name: str, default: Any) -> Any:
    try:
        value = st.secrets[name]
    except (KeyError, StreamlitSecretNotFoundError):
        value = _MISSING

    if value is not _MISSING:
        return value
    return os.getenv(name, default)


def _string(name: str, default: str) -> str:
    value = _get(name, default)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return (
        value.strip()
        if name in {
            "OPENROUTER_API_KEY",
            "QDRANT_API_KEY",
            "QDRANT_URL",
            "QDRANT_COLLECTION_NAME",
            "CREWAI_API_KEY",
            "CREWAI_BASE_URL",
            "CREWAI_LLM_MODEL",
            "CREWAI_LLM_PROVIDER",
        }
        else value
    )


def _int(name: str, default: int) -> int:
    value = _get(name, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer") from None


def _float(name: str, default: float) -> float:
    value = _get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None


def _bool(name: str, default: bool) -> bool:
    value = _get(name, str(default).lower())
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{name} must be true or false")


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str = field(default="", repr=False)
    qdrant_api_key: str = field(default="", repr=False)
    crewai_api_key: str = field(default="", repr=False)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    crewai_base_url: str = ""
    crewai_llm_provider: str = "openrouter"
    openrouter_model: str = "google/gemma-3-27b-it:free"
    crewai_llm_model: str = ""
    openrouter_fallback_model: str = "qwen/qwen3-4b:free"
    openrouter_http_referer: str = ""
    openrouter_app_title: str = "Russian Learning RAG"
    embedding_model: str = "intfloat/multilingual-e5-base"
    qdrant_url: str = "data/qdrant"
    qdrant_collection_name: str = "russian_rag"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    rrf_k: int = 60
    similarity_threshold: float = 0.0
    use_hybrid_retriever: bool = True
    use_bm25: bool = True
    use_vector_db: bool = True
    use_reranker: bool = True
    web_search_provider: str = "duckduckgo"
    index_dir: Path = Path("data/index")
    student_db_path: Path = Path("data/student_memory.db")
    whisper_model: str = "openai/whisper-large-v3"
    whisper_adapter: str = "ma4389/Whisper-Fine"
    whisper_device: str = "auto"
    whisper_max_upload_mb: int = 25
    crewai_timeout_seconds: int = 120

    @property
    def openrouter_models(self) -> list[str]:
        models = [self.openrouter_model]
        if self.openrouter_fallback_model and self.openrouter_fallback_model not in models:
            models.append(self.openrouter_fallback_model)
        return [model for model in models if model.endswith(":free")]


def get_settings() -> Settings:
    return Settings(
        openrouter_api_key=_string("OPENROUTER_API_KEY", ""),
        qdrant_api_key=_string("QDRANT_API_KEY", ""),
        crewai_api_key=_string("CREWAI_API_KEY", ""),
        openrouter_base_url=_string("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        crewai_base_url=_string("CREWAI_BASE_URL", ""),
        crewai_llm_provider=_string("CREWAI_LLM_PROVIDER", "openrouter").lower(),
        openrouter_model=_string("OPENROUTER_MODEL", "google/gemma-3-27b-it:free"),
        crewai_llm_model=_string("CREWAI_LLM_MODEL", ""),
        openrouter_fallback_model=_string("OPENROUTER_FALLBACK_MODEL", "qwen/qwen3-4b:free"),
        openrouter_http_referer=_string("OPENROUTER_HTTP_REFERER", ""),
        openrouter_app_title=_string("OPENROUTER_APP_TITLE", "Russian Learning RAG"),
        embedding_model=_string("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        qdrant_url=_string("QDRANT_URL", "data/qdrant"),
        qdrant_collection_name=_string("QDRANT_COLLECTION_NAME", "russian_rag"),
        reranker_model=_string("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        chunk_size=_int("CHUNK_SIZE", 900),
        chunk_overlap=_int("CHUNK_OVERLAP", 150),
        top_k=_int("TOP_K", 5),
        rrf_k=_int("RRF_K", 60),
        similarity_threshold=_float("SIMILARITY_THRESHOLD", 0.0),
        use_hybrid_retriever=_bool("USE_HYBRID_RETRIEVER", True),
        use_bm25=_bool("USE_BM25", True),
        use_vector_db=_bool("USE_VECTOR_DB", True),
        use_reranker=_bool("USE_RERANKER", True),
        web_search_provider=_string("WEB_SEARCH_PROVIDER", "duckduckgo"),
        index_dir=Path(_string("INDEX_DIR", "data/index")),
        student_db_path=Path(_string("STUDENT_DB_PATH", "data/student_memory.db")),
        whisper_model=_string("WHISPER_MODEL", "openai/whisper-large-v3"),
        whisper_adapter=_string("WHISPER_ADAPTER", "ma4389/Whisper-Fine"),
        whisper_device=_string("WHISPER_DEVICE", "auto"),
        whisper_max_upload_mb=_int("WHISPER_MAX_UPLOAD_MB", 25),
        crewai_timeout_seconds=_int("CREWAI_TIMEOUT_SECONDS", 120),
    )
