"""Request/response models for the REST API (also drive the Swagger docs at /docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000,
                          examples=["Who ate the Gomu Gomu no Mi?"])
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    progress_arc: str | None = Field(
        default=None, description="Latest arc the user has seen; later spoilers are filtered out.",
        examples=["Alabasta"])
    top_k: int | None = Field(default=None, ge=1, le=10)


class Source(BaseModel):
    id: str
    title: str
    category: str
    part: str
    page: int
    spoiler: str
    snippet: str
    score: float = Field(description="Hybrid-search (RRF) score")
    rerank_score: float | None = Field(default=None, description="Reranker relevance, 0-10")


class RetrievalInfo(BaseModel):
    semantic_search: str = Field(description="Embedding model, or 'tfidf' when offline")
    candidates: int = Field(description="Hybrid-search results sent to the reranker")
    reranked: bool
    reranker: str | None = Field(description="Reranking model, or null when off")
    passages: int = Field(description="Passages the answer model received")


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    mode: str = Field(description="Which generator answered: openai, extractive, or "
                                  "extractive-fallback (the LLM call failed)")
    model: str | None = Field(default=None, description="LLM model used, e.g. gpt-4.1-mini")
    spoiler_limit: str | None = None
    retrieval: RetrievalInfo


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Defaults to TOP_K")
    progress_arc: str | None = None
    rerank: bool = Field(default=True, description="Set false to see hybrid search alone")


class SearchHit(Source):
    text: str
    ranks: dict[str, int] = Field(description="Position in each ranker, e.g. {'bm25': 1, 'dense': 3}")


class SearchResponse(BaseModel):
    reranked: bool
    candidates: list[SearchHit] = Field(description="Hybrid-search output (CANDIDATE_K), best first")
    results: list[SearchHit] = Field(description="Final top-k after reranking")


class Arc(BaseModel):
    index: int
    name: str
    saga: str


class Health(BaseModel):
    status: str
    chunks: int
    document: str
    semantic_search: str
    candidate_k: int
    reranker: str | None
    top_k: int
    generator: str
    model: str | None
    available_models: dict[str, list[str]]
