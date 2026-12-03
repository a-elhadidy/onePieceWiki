"""FastAPI application exposing the One Piece RAG system as a REST API.

Run:  uvicorn app.main:app --reload --port 8000     (from the backend/ folder)
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .config import get_settings
from .rag.arcs import arc_list
from .rag.models import EmbeddingModel, LLMModel
from .rag.pipeline import RAGPipeline
from .rag.retriever import Hit
from .schemas import (Arc, ChatRequest, ChatResponse, Health, RetrievalInfo, SearchHit,
                      SearchRequest, SearchResponse, Source)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
settings = get_settings()


def make_pipeline(s) -> RAGPipeline:
    return RAGPipeline(s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build (or load) the index once at startup and share it across requests.
    app.state.rag = make_pipeline(settings)
    yield


app = FastAPI(
    title="OnePieceWiki RAG API",
    version="1.0.0",
    description="Ask questions about One Piece. Answers are retrieved from a PDF knowledge base.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _rag(request: Request) -> RAGPipeline:
    return request.app.state.rag


def _source(hit: Hit) -> dict:
    c = hit.chunk
    snippet = c.text if len(c.text) <= 220 else c.text[:217].rsplit(" ", 1)[0] + "..."
    return dict(id=c.id, title=c.section, category=c.category, part=c.part,
                page=c.page_start, spoiler=c.spoiler, snippet=snippet, score=round(hit.score, 4),
                rerank_score=hit.rerank_score)


def _semantic(rag: RAGPipeline) -> str:
    return rag.settings.embedding_model.value if rag.retriever.dense is not None else "tfidf"


@app.get("/health", response_model=Health, tags=["system"])
def health(request: Request):
    rag = _rag(request)
    s = rag.settings
    return Health(status="ok", chunks=len(rag.chunks), document=s.kb_pdf_path.name,
                  semantic_search=_semantic(rag), candidate_k=s.candidate_k,
                  reranker=rag.reranker.model, top_k=s.top_k,
                  generator=rag.generator.name, model=rag.generator.model,
                  available_models={"llm": [m.value for m in LLMModel],
                                    "embedding": [m.value for m in EmbeddingModel]})


@app.get("/arcs", response_model=list[Arc], tags=["knowledge base"])
def arcs():
    """Story arcs in order; use a name as `progress_arc` to avoid spoilers."""
    return arc_list()


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(body: ChatRequest, request: Request):
    """Answer a question with retrieval-augmented generation."""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    rag = _rag(request)
    result = rag.answer(
        question,
        history=[m.model_dump() for m in body.history],
        progress_arc=body.progress_arc,
        top_k=body.top_k,
    )
    # One source per section keeps the list readable.
    seen, sources = set(), []
    for h in result.hits:
        if h.chunk.section not in seen:
            seen.add(h.chunk.section)
            sources.append(Source(**_source(h)))
    retrieval = RetrievalInfo(semantic_search=_semantic(rag), candidates=result.candidates,
                              reranked=result.reranked,
                              reranker=rag.reranker.model if result.reranked else None,
                              passages=len(result.hits))
    return ChatResponse(answer=result.answer, sources=sources, mode=result.mode,
                        model=result.model, spoiler_limit=body.progress_arc, retrieval=retrieval)


@app.post("/search", response_model=SearchResponse, tags=["knowledge base"])
def search(body: SearchRequest, request: Request):
    """Every retrieval stage, for debugging: the hybrid-search candidates and the final
    top-k after reranking (no answer is generated)."""
    r = _rag(request).retrieve(body.query, body.progress_arc, body.top_k, rerank=body.rerank)

    def to_hit(h: Hit) -> SearchHit:
        return SearchHit(**_source(h), text=h.chunk.text, ranks=h.ranks)

    return SearchResponse(reranked=r.reranked, candidates=[to_hit(h) for h in r.candidates],
                          results=[to_hit(h) for h in r.hits])


@app.get("/document", tags=["knowledge base"])
def document():
    """The knowledge-base PDF itself (sources link to it with #page=N)."""
    if not settings.kb_pdf_path.exists():
        raise HTTPException(status_code=404, detail="Knowledge base PDF not found.")
    return FileResponse(settings.kb_pdf_path, media_type="application/pdf",
                        filename=settings.kb_pdf_path.name,
                        content_disposition_type="inline")
