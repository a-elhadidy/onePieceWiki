"""Settings, read from environment variables (and backend/.env if python-dotenv is installed)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .rag.models import (EmbeddingModel, LLMModel, parse_embedding_model, parse_model,
                         parse_rerank_model)

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent

try:  # optional
    from dotenv import load_dotenv

    load_dotenv(BACKEND_DIR / ".env")
except ImportError:
    pass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _flag(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # ---- knowledge base ------------------------------------------------------
    kb_pdf_path: Path = field(default_factory=lambda: Path(_env(
        "KB_PDF_PATH", str(PROJECT_DIR / "knowledge_base" / "onepiece_knowledge_base.pdf"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(BACKEND_DIR / "storage"))))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "700")))

    # ---- retrieval: hybrid search -> candidates -> rerank -> top_k --------------
    # Semantic search model (EmbeddingModel enum); default text-embedding-3-small
    embedding_model: EmbeddingModel = field(
        default_factory=lambda: parse_embedding_model(_env("EMBEDDING_MODEL")))
    candidate_k: int = field(default_factory=lambda: int(_env("CANDIDATE_K", "30")))
    rerank: bool = field(default_factory=lambda: _flag("RERANK", True))
    # Reranking model (LLMModel enum); default gpt-4.1-mini
    rerank_model: LLMModel = field(default_factory=lambda: parse_rerank_model(_env("RERANK_MODEL")))
    # Reranked passages scoring below this (0-10) are dropped as irrelevant
    min_rerank_score: float = field(default_factory=lambda: float(_env("MIN_RERANK_SCORE", "3")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    max_per_section: int = field(default_factory=lambda: int(_env("MAX_PER_SECTION", "2")))

    # ---- answer generation -------------------------------------------------------
    # openai = the LLM writes every answer (default); extractive = offline, no LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai").lower())
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    # Answer model (LLMModel enum); default gpt-4.1-mini
    openai_model: LLMModel = field(default_factory=lambda: parse_model(_env("OPENAI_MODEL")))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.2")))
    llm_max_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_TOKENS", "600")))

    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in _env("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()])

    @property
    def has_openai_key(self) -> bool:
        """False for an empty key or the placeholder shipped in .env."""
        key = self.openai_api_key
        return bool(key) and not key.lower().startswith(("your-", "sk-your", "replace", "changeme"))


def get_settings() -> Settings:
    return Settings()
