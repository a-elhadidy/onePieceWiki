"""Reranking: an LLM reads the question together with each of the ~30 candidates from
hybrid search and scores how well each one answers it. Only the best few go on to the
answer model, which keeps its context small and on-topic.

Why rerank: hybrid search ranks each chunk on its own similarity to the question.
A reranker compares question and passage directly, so it can tell that
"Akainu killed Ace" answers "who killed Ace?" better than a passage that merely
mentions Ace and Akainu many times.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import replace
from typing import Protocol

from .models import LLMModel
from .retriever import Hit

log = logging.getLogger(__name__)

RERANK_PROMPT = """You grade passages from a One Piece knowledge base for a question-answering system.
For each numbered passage, give a relevance score from 0 to 10:
10 = directly answers the question
6-9 = contains important facts for the answer
3-5 = related background
0-2 = not useful for this question
Judge only relevance to the question, not writing quality.
Reply with JSON only: {"scores": [{"id": 1, "score": 7}, ...]} including every passage id."""


class Reranker(Protocol):
    name: str
    model: str | None

    def rerank(self, query: str, hits: list[Hit]) -> tuple[list[Hit], bool]:
        """Return (hits sorted best first, whether reranking actually happened)."""
        ...


class NoReranker:
    """Keeps the hybrid-search order (offline mode, or RERANK=false)."""

    name = "none"
    model = None

    def rerank(self, query: str, hits: list[Hit]) -> tuple[list[Hit], bool]:
        return hits, False


class LLMReranker:
    """Scores all candidates in one chat call with JSON output."""

    name = "llm"

    def __init__(self, client, model: LLMModel, max_passage_chars: int = 700):
        self.client = client
        self.model = model.value
        self.max_passage_chars = max_passage_chars

    def _prompt(self, query: str, hits: list[Hit]) -> str:
        parts = [f"Question: {query}\n\nPassages:"]
        for i, h in enumerate(hits, start=1):
            text = h.chunk.text[: self.max_passage_chars]
            parts.append(f"[{i}] {h.chunk.section}\n{text}")
        return "\n\n".join(parts)

    def rerank(self, query: str, hits: list[Hit]) -> tuple[list[Hit], bool]:
        if len(hits) <= 1:
            return [replace(h, rerank_score=10.0) for h in hits], bool(hits)
        try:
            resp = self.client.chat.completions.create(
                model=self.model, temperature=0, max_tokens=40 + 14 * len(hits),
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": RERANK_PROMPT},
                          {"role": "user", "content": self._prompt(query, hits)}])
            scores = parse_scores(resp.choices[0].message.content or "", len(hits))
        except Exception as exc:  # network, auth or malformed output
            log.warning("Reranking failed (%s); keeping hybrid-search order", exc)
            return hits, False
        scored = [replace(h, rerank_score=scores.get(i + 1, 0.0)) for i, h in enumerate(hits)]
        # Stable sort: ties keep their hybrid-search order.
        order = sorted(range(len(scored)), key=lambda i: (-scored[i].rerank_score, i))
        return [scored[i] for i in order], True


def parse_scores(raw: str, n: int) -> dict[int, float]:
    """{"scores": [{"id": 1, "score": 7}, ...]} -> {1: 7.0, ...}; tolerant of extra text."""
    m = re.search(r"\{.*\}", raw, re.S)
    data = json.loads(m.group(0) if m else raw)
    items = data.get("scores", data) if isinstance(data, dict) else data
    out: dict[int, float] = {}
    if isinstance(items, dict):  # {"1": 7, "2": 3}
        items = [{"id": k, "score": v} for k, v in items.items()]
    for it in items:
        try:
            pid, score = int(it["id"]), float(it["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= pid <= n:
            out[pid] = max(0.0, min(10.0, score))
    if not out:
        raise ValueError("reranker returned no usable scores")
    return out
