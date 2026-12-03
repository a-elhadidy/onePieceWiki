"""Tests for the OpenAI path: embeddings, hybrid search, reranking and answering.
All calls go to tests/fake_openai.py, never the network."""
import dataclasses

import pytest

from app.config import Settings
from app.rag.generator import NOT_FOUND, ExtractiveGenerator, OpenAIGenerator
from app.rag.models import (DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, DEFAULT_RERANK_MODEL,
                            EmbeddingModel, LLMModel, parse_embedding_model, parse_model,
                            parse_rerank_model)
from app.rag.openai_client import make_openai_client
from app.rag.pipeline import RAGPipeline
from app.rag.reranker import LLMReranker, NoReranker, parse_scores
from tests.fake_openai import FakeOpenAI


# ---- model enums ------------------------------------------------------------------
def test_defaults():
    assert DEFAULT_MODEL is LLMModel.GPT_4_1_MINI
    assert DEFAULT_RERANK_MODEL is LLMModel.GPT_4_1_MINI
    assert DEFAULT_EMBEDDING_MODEL is EmbeddingModel.TEXT_EMBEDDING_3_SMALL
    assert parse_model(None) is LLMModel.GPT_4_1_MINI
    assert parse_rerank_model("gpt-4.1-nano") is LLMModel.GPT_4_1_NANO
    assert parse_embedding_model("text-embedding-3-large") is EmbeddingModel.TEXT_EMBEDDING_3_LARGE


@pytest.mark.parametrize("fn,bad,setting", [(parse_model, "gpt-4.1-mni", "OPENAI_MODEL"),
                                            (parse_embedding_model, "text-embed-small", "EMBEDDING_MODEL")])
def test_unknown_models_are_rejected_with_the_allowed_list(fn, bad, setting):
    with pytest.raises(ValueError, match=setting):
        fn(bad)


def test_placeholder_key_means_offline(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "your-openai-api-key-here")
    s = Settings()
    assert not s.has_openai_key and make_openai_client(s) is None


# ---- hybrid search + embeddings ---------------------------------------------------
def test_full_pipeline_uses_every_stage(llm_rag, fake):
    res = llm_rag.answer("Who ate the Gomu Gomu no Mi?")
    s = llm_rag.settings
    assert llm_rag.retriever.semantic_ranker == "dense"
    assert res.candidates == s.candidate_k == 30
    assert res.reranked and 0 < len(res.hits) <= s.top_k == 5
    assert all(h.rerank_score is not None and h.rerank_score >= s.min_rerank_score for h in res.hits)
    assert (res.mode, res.model) == ("openai", "gpt-4.1-mini")
    # one rerank call over all 30 candidates, one answer call over the final 5
    assert len(fake.rerank_calls) == 1 and fake.rerank_calls[0]["model"] == "gpt-4.1-mini"
    assert fake.rerank_calls[0]["messages"][-1]["content"].count("\n\n[") == 30
    answer_prompt = fake.answer_calls[0]["messages"][-1]["content"]
    assert f"[{len(res.hits)}]" in answer_prompt and f"[{len(res.hits) + 1}]" not in answer_prompt


def test_candidates_come_from_both_bm25_and_embeddings(llm_rag):
    cands = llm_rag.retriever.candidates("Who ate the Gomu Gomu no Mi?", 30)
    rankers = set().union(*(h.ranks for h in cands))
    assert {"bm25", "dense"} <= rankers and "tfidf" not in rankers


def test_embeddings_are_cached_between_restarts(llm_settings):
    first = FakeOpenAI()
    RAGPipeline(llm_settings, client=first)
    assert sum(c["n"] for c in first.embedding_calls) > 150  # every chunk embedded once
    assert {c["model"] for c in first.embedding_calls} == {"text-embedding-3-small"}

    second = FakeOpenAI()
    RAGPipeline(llm_settings, client=second)
    assert second.embedding_calls == []  # loaded from storage/embeddings_*.npz


# ---- reranking ------------------------------------------------------------------
def test_reranker_reorders_candidates(rag):
    cands = rag.retriever.candidates("Who killed Ace?", 10)
    n = len(cands)
    # Grade the last candidate highest: it must come first after reranking.
    reply = '{"scores": [' + ",".join(f'{{"id": {i}, "score": {9 if i == n else 1}}}'
                                      for i in range(1, n + 1)) + "]}"
    reranker = LLMReranker(FakeOpenAI(rerank_reply=reply), LLMModel.GPT_4_1_MINI)
    out, reranked = reranker.rerank("Who killed Ace?", cands)
    assert reranked and out[0].chunk.id == cands[-1].chunk.id and out[0].rerank_score == 9


def test_reranker_failure_keeps_hybrid_order(rag):
    cands = rag.retriever.candidates("Who killed Ace?", 10)
    for bad in ["not json", RuntimeError("429 rate limited")]:
        out, reranked = LLMReranker(FakeOpenAI(rerank_reply=bad), LLMModel.GPT_4_1_MINI).rerank("q", cands)
        assert not reranked and [h.chunk.id for h in out] == [h.chunk.id for h in cands]


def test_irrelevant_candidates_are_dropped_and_llm_not_called(llm_settings):
    fake = FakeOpenAI(rerank_reply='{"scores": [{"id": 1, "score": 0}]}')
    rag = RAGPipeline(llm_settings, client=fake)
    res = rag.answer("What is the capital of Australia?")
    assert res.hits == [] and res.answer == NOT_FOUND and fake.answer_calls == []


def test_rerank_can_be_switched_off(llm_settings, fake):
    rag = RAGPipeline(dataclasses.replace(llm_settings, rerank=False), client=fake)
    res = rag.answer("Who killed Ace?")
    assert isinstance(rag.reranker, NoReranker) and not res.reranked and fake.rerank_calls == []


@pytest.mark.parametrize("raw,expected", [
    ('{"scores": [{"id": 1, "score": 7}, {"id": 2, "score": 12}]}', {1: 7.0, 2: 10.0}),
    ('Sure! {"scores": [{"id": "3", "score": "4.5"}]}', {3: 4.5}),
    ('{"1": 2, "2": 8}', {1: 2.0, 2: 8.0}),
])
def test_parse_scores(raw, expected):
    assert parse_scores(raw, 3) == expected


# ---- answer generation ------------------------------------------------------------
def test_generator_sends_model_context_and_history(rag):
    fake = FakeOpenAI(answer_reply="Luffy ate it [1].")
    gen = OpenAIGenerator(LLMModel.GPT_4_1, fake)
    hits = rag.search("Who ate the Gomu Gomu no Mi?")
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert gen.generate("Who ate the Gomu Gomu no Mi?", hits, history) == ("Luffy ate it [1].", "openai")
    call = fake.answer_calls[0]
    assert call["model"] == "gpt-4.1"
    assert call["messages"][0]["role"] == "system" and call["messages"][1:3] == history
    assert "[1]" in call["messages"][-1]["content"]


def test_generator_failure_falls_back_to_extractive(rag):
    gen = OpenAIGenerator(LLMModel.GPT_4_1_MINI, FakeOpenAI(answer_reply=RuntimeError("401")))
    answer, mode = gen.generate("Who ate the Gomu Gomu no Mi?", rag.search("Who ate the Gomu Gomu no Mi?"), [])
    assert mode == "extractive-fallback" and "Luffy" in answer


def test_offline_pipeline_has_no_llm_parts(rag):
    assert rag.retriever.semantic_ranker == "tfidf"
    assert isinstance(rag.reranker, NoReranker) and isinstance(rag.generator, ExtractiveGenerator)
