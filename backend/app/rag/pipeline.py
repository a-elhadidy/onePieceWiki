"""RAG pipeline.

Ingest (offline):  PDF -> chunks.json (+ cached embeddings)
Answer (online):
    1. follow-up rewrite   "what is his bounty?" + previous question
    2. spoiler filter      chunks tagged after the user's arc are excluded
    3. hybrid search       BM25 + embeddings, fused with RRF -> top CANDIDATE_K (30)
    4. rerank              LLM scores the 30 candidates 0-10, drops weak ones
    5. top_k               best TOP_K (5) chunks, max 2 per section
    6. generate            answer model writes the answer from those 5, with citations
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from .arcs import MAX_INDEX, arc_index
from .embeddings import EmbeddingIndex
from .generator import ExtractiveGenerator, Generator, OpenAIGenerator
from .loader import Chunk, load_chunks
from .openai_client import make_openai_client
from .reranker import LLMReranker, NoReranker, Reranker
from .retriever import Hit, HybridRetriever, diversify

log = logging.getLogger(__name__)

CHUNKS_FILE = "chunks.json"
_FOLLOW_UP = re.compile(r"\b(he|him|his|she|her|they|them|their|it|its|that|this|there)\b", re.I)


def ingest(settings: Settings) -> list[Chunk]:
    """Parse the PDF and persist the chunks so they can be inspected and reloaded."""
    t0 = time.perf_counter()
    chunks = load_chunks(settings.kb_pdf_path, chunk_size=settings.chunk_size)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(settings.kb_pdf_path.name),
        "source_mtime": settings.kb_pdf_path.stat().st_mtime,
        "chunk_size": settings.chunk_size,
        "chunks": [c.to_dict() for c in chunks],
    }
    (settings.index_dir / CHUNKS_FILE).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    log.info("Ingested %d chunks from %s in %.2fs", len(chunks), settings.kb_pdf_path,
             time.perf_counter() - t0)
    return chunks


def load_or_ingest(settings: Settings) -> list[Chunk]:
    path = settings.index_dir / CHUNKS_FILE
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        fresh = (data.get("source_mtime") == settings.kb_pdf_path.stat().st_mtime
                 and data.get("chunk_size") == settings.chunk_size)
        if fresh:
            return [Chunk(**c) for c in data["chunks"]]
        log.info("Knowledge base changed; re-ingesting")
    return ingest(settings)


_UNSET = object()


def make_generator(settings: Settings, client) -> Generator:
    """The LLM generator when configured and a client exists; otherwise extractive."""
    if settings.llm_provider not in ("openai", "extractive"):
        raise ValueError(f"LLM_PROVIDER must be 'openai' or 'extractive', not '{settings.llm_provider}'")
    if settings.llm_provider == "extractive" or client is None:
        return ExtractiveGenerator()
    return OpenAIGenerator(settings.openai_model, client, settings.llm_temperature,
                           settings.llm_max_tokens)


def make_reranker(settings: Settings, client) -> Reranker:
    if not settings.rerank or client is None:
        return NoReranker()
    return LLMReranker(client, settings.rerank_model)


@dataclass
class Retrieval:
    query: str
    candidates: list[Hit]  # hybrid search output, best first
    hits: list[Hit]  # final top_k passed to the answer model
    reranked: bool
    max_spoiler: int | None


@dataclass
class Answer:
    answer: str
    hits: list[Hit]
    mode: str
    model: str | None
    max_spoiler: int | None
    retrieval_query: str
    candidates: int = 0
    reranked: bool = False


class RAGPipeline:
    def __init__(self, settings: Settings, generator: Generator | None = None, client=_UNSET):
        """`client` defaults to a real OpenAI client built from settings; pass a fake in tests
        or None to force offline mode."""
        self.settings = settings
        self.chunks = load_or_ingest(settings)
        self.client = make_openai_client(settings) if client is _UNSET else client

        dense = None
        if self.client is not None:
            try:
                dense = EmbeddingIndex(self.client, settings.embedding_model, self.chunks,
                                       cache_dir=settings.index_dir)
            except Exception as exc:  # bad key, network down, ...
                log.error("Could not build the embedding index (%s); using TF-IDF instead.", exc)
        self.retriever = HybridRetriever(self.chunks, dense)
        self.reranker = make_reranker(settings, self.client)
        self.generator = generator or make_generator(settings, self.client)
        log.info("RAG ready: %d chunks | hybrid search: bm25 + %s | rerank: %s | answers: %s",
                 len(self.chunks),
                 settings.embedding_model.value if dense else "tfidf (offline)",
                 self.reranker.model or "off",
                 self.generator.model or self.generator.name)

    @staticmethod
    def retrieval_query(question: str, history: list[dict] | None) -> str:
        """Short follow-ups like "what is his bounty?" borrow the previous user question."""
        prev = [m["content"] for m in (history or []) if m.get("role") == "user"]
        if prev and _FOLLOW_UP.search(question):
            return f"{question} {prev[-1]}"
        return question

    @staticmethod
    def _max_spoiler(progress_arc: str | None) -> int | None:
        max_spoiler = arc_index(progress_arc) if progress_arc else None
        return None if max_spoiler == MAX_INDEX else max_spoiler

    def retrieve(self, query: str, progress_arc: str | None = None, top_k: int | None = None,
                 rerank: bool = True) -> Retrieval:
        """Hybrid search -> top CANDIDATE_K -> rerank -> top_k."""
        s = self.settings
        max_spoiler = self._max_spoiler(progress_arc)
        candidates = self.retriever.candidates(query, s.candidate_k, max_spoiler)
        ordered, reranked = (self.reranker.rerank(query, candidates) if rerank
                             else (candidates, False))
        if reranked:
            ordered = [h for h in ordered if h.rerank_score >= s.min_rerank_score]
        hits = diversify(ordered, top_k or s.top_k, s.max_per_section)
        return Retrieval(query, candidates, hits, reranked, max_spoiler)

    def search(self, query: str, top_k: int | None = None,
               progress_arc: str | None = None) -> list[Hit]:
        return self.retrieve(query, progress_arc, top_k).hits

    def answer(self, question: str, history: list[dict] | None = None,
               progress_arc: str | None = None, top_k: int | None = None) -> Answer:
        query = self.retrieval_query(question, history)
        r = self.retrieve(query, progress_arc, top_k)
        subjects = self.retriever.named_subjects(query)
        text, mode = self.generator.generate(question, r.hits, history or [], subjects)
        model = self.generator.model if mode == self.generator.name else None
        return Answer(text, r.hits, mode, model, r.max_spoiler, query,
                      candidates=len(r.candidates), reranked=r.reranked)
