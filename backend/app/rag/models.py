"""The OpenAI models the backend can use, as enums so they are easy to switch.

Three settings in backend/.env pick from these enums:

    OPENAI_MODEL     answer generation   (LLMModel, default gpt-4.1-mini)
    RERANK_MODEL     reranking           (LLMModel, default gpt-4.1-mini)
    EMBEDDING_MODEL  semantic search     (EmbeddingModel, default text-embedding-3-small)

To support a new model, add one line to the matching enum.
"""
from __future__ import annotations

from enum import Enum
from typing import TypeVar


class LLMModel(str, Enum):
    """Chat models, used for answering and for reranking."""

    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_1 = "gpt-4.1"
    GPT_4_1_NANO = "gpt-4.1-nano"
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"


class EmbeddingModel(str, Enum):
    """Embedding models, used for semantic search."""

    TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    TEXT_EMBEDDING_ADA_002 = "text-embedding-ada-002"


DEFAULT_MODEL = LLMModel.GPT_4_1_MINI
DEFAULT_RERANK_MODEL = LLMModel.GPT_4_1_MINI
DEFAULT_EMBEDDING_MODEL = EmbeddingModel.TEXT_EMBEDDING_3_SMALL

E = TypeVar("E", LLMModel, EmbeddingModel)


def _parse(enum: type[E], value: str | None, default: E, setting: str) -> E:
    if not value or not value.strip():
        return default
    try:
        return enum(value.strip())
    except ValueError:
        allowed = ", ".join(m.value for m in enum)
        raise ValueError(f"Unknown {setting} '{value}'. Use one of: {allowed} "
                         f"(or add it to {enum.__name__} in app/rag/models.py).") from None


def parse_model(value: str | None) -> LLMModel:
    """OPENAI_MODEL -> LLMModel (fails loudly on typos)."""
    return _parse(LLMModel, value, DEFAULT_MODEL, "OPENAI_MODEL")


def parse_rerank_model(value: str | None) -> LLMModel:
    """RERANK_MODEL -> LLMModel."""
    return _parse(LLMModel, value, DEFAULT_RERANK_MODEL, "RERANK_MODEL")


def parse_embedding_model(value: str | None) -> EmbeddingModel:
    """EMBEDDING_MODEL -> EmbeddingModel."""
    return _parse(EmbeddingModel, value, DEFAULT_EMBEDDING_MODEL, "EMBEDDING_MODEL")
