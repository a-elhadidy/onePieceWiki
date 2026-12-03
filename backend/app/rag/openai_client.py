"""One shared OpenAI client for embeddings, reranking and answer generation."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def make_openai_client(settings):
    """Return an `openai.OpenAI` client, or None when there is no usable key or package.

    With None, the pipeline runs offline: TF-IDF instead of embeddings, no reranking,
    extractive answers.
    """
    if not settings.has_openai_key:
        log.warning("OPENAI_API_KEY is not set (or is still the placeholder in .env). Running "
                    "offline: no embeddings, no reranking, extractive answers.")
        return None
    try:
        import openai
    except ImportError:
        log.error("The 'openai' package is missing (pip install -r requirements.txt); running offline.")
        return None
    return openai.OpenAI(api_key=settings.openai_api_key,
                         base_url=settings.openai_base_url or None, timeout=30)
