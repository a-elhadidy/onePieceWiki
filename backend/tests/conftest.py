import dataclasses
import os

import pytest

from app.config import Settings
from app.rag.pipeline import RAGPipeline
from tests.fake_openai import FakeOpenAI


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    # Throwaway index dir and no key, so tests never call the real API.
    os.environ["LLM_PROVIDER"] = "extractive"
    os.environ["OPENAI_API_KEY"] = ""
    os.environ["INDEX_DIR"] = str(tmp_path_factory.mktemp("storage"))
    return Settings()


@pytest.fixture(scope="session")
def rag(settings):
    """Offline pipeline: BM25 + TF-IDF, no reranking, extractive answers."""
    return RAGPipeline(settings, client=None)


@pytest.fixture
def fake():
    return FakeOpenAI()


@pytest.fixture
def llm_settings(settings, tmp_path):
    """Settings for the full OpenAI path (with a fake client)."""
    return dataclasses.replace(settings, llm_provider="openai", index_dir=tmp_path)


@pytest.fixture
def llm_rag(llm_settings, fake):
    """Full pipeline: BM25 + embeddings -> 30 candidates -> rerank -> top 5 -> LLM, all faked."""
    return RAGPipeline(llm_settings, client=fake)
