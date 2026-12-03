"""Answer generation.

Two interchangeable generators:
- OpenAIGenerator (default): sends the reranked top passages to an OpenAI chat model
  (gpt-4.1-mini unless OPENAI_MODEL says otherwise) with instructions to answer only
  from them and cite sources as [1], [2].
- ExtractiveGenerator: picks the sentences from the retrieved chunks that best match
  the question. Fully offline; used when no API key is set and as the fallback when an
  LLM call fails.
"""
from __future__ import annotations

import logging
import re
from typing import Protocol

import numpy as np
from sklearn.metrics.pairwise import linear_kernel

from .loader import split_sentences
from .models import LLMModel
from .retriever import Hit, make_tfidf, tokenize

log = logging.getLogger(__name__)

NOT_FOUND = ("I couldn't find that in the One Piece knowledge base. Try naming a character, "
             "island or arc, or loosen the spoiler setting.")

SYSTEM_PROMPT = """You are OnePieceWiki, an assistant that answers questions about the anime and manga One Piece.
Answer ONLY from the numbered context passages provided. If the passages do not contain the answer, say you don't know based on the knowledge base.
Cite the passages you used like [1] or [2]. Keep answers concise: 2-6 sentences unless the user asks for more.
Never reveal story events beyond what the passages contain; the passages were already filtered to the user's spoiler level."""


class Generator(Protocol):
    name: str

    def generate(self, question: str, hits: list[Hit], history: list[dict],
                 subjects: set[str] | None = None) -> tuple[str, str]:
        """Return (answer, mode) where mode says which generator produced it.
        `subjects` are name tokens the question is about (e.g. {"sanji"})."""
        ...


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        blocks.append(f"[{i}] {c.section} (page {c.page_start}, spoiler level: {c.spoiler})\n{c.text}")
    return "\n\n".join(blocks)


class ExtractiveGenerator:
    name = "extractive"
    model: str | None = None

    def __init__(self, max_sentences: int = 3, min_score: float = 0.08, min_best: float = 0.15):
        self.max_sentences = max_sentences
        self.min_score = min_score  # for supporting sentences
        self.min_best = min_best  # the best sentence must clear this, else "not found"

    def generate(self, question: str, hits: list[Hit], history: list[dict] | None = None,
                 subjects: set[str] | None = None) -> tuple[str, str]:
        return self.answer(question, hits, subjects), self.name

    def answer(self, question: str, hits: list[Hit], subjects: set[str] | None = None) -> str:
        if not hits:
            return NOT_FOUND
        cands: list[tuple[int, str]] = []  # (hit rank, sentence as shown)
        raw: list[str] = []  # sentence as written, used for scoring
        opening: set[int] = set()  # index of each section's first sentence
        for r, h in enumerate(hits):
            first = h.chunk.id.endswith("-c00")
            for sent in split_sentences(h.chunk.text):
                if _META_LINE.match(sent):
                    continue
                if first:
                    opening.add(len(cands))
                    first = False
                cands.append((r, _resolve_pronoun(sent, h.chunk.section, h.chunk.category)))
                raw.append(sent)
        if not cands:
            return NOT_FOUND
        shown = [c for _, c in cands]
        vec = make_tfidf()
        try:
            vec.fit(raw + shown + [question])
        except ValueError:  # nothing but stop words
            return hits[0].chunk.text
        q = vec.transform([question])
        m = vec.transform(raw)
        # Score the sentence as written, or with "He"/"His" resolved to the subject's
        # name (discounted, so a bare name match doesn't beat a real answer).
        sims = np.maximum(linear_kernel(q, m).ravel(),
                          0.8 * linear_kernel(q, vec.transform(shown)).ravel())

        scores = np.array(sims, dtype=float)
        faq_answer: set[int] = set()
        for i, (r, s) in enumerate(cands):
            # FAQ pattern: a matching question sentence lends its score to the answer after it.
            if s.endswith("?"):
                if i + 1 < len(cands) and cands[i + 1][0] == r:
                    scores[i + 1] = max(scores[i + 1], sims[i] + 0.05)
                    if sims[i] >= 0.3:  # the FAQ question really is this question
                        faq_answer.add(i + 1)
                scores[i] = 0.0
        if subjects:
            # The question is about someone/somewhere specific: a sentence that never
            # mentions them is probably about someone else ("Luffy's bounty" for Sanji).
            for i, (_, s) in enumerate(cands):
                if i not in faq_answer and not subjects & set(tokenize(s)):
                    scores[i] *= 0.4
        if dm := _DEFINITION_Q.match(question.strip()):
            # "Who is X?" / "What is X?": prefer sentences that define X.
            subject = re.compile(rf"^(the\s+)?{re.escape(dm['subject'])}\b[^.]*?\b(is|are|was|were)\b", re.I)
            for i, s in enumerate(raw):
                if subject.match(s):
                    scores[i] += 0.2
                elif i in opening and sims[i] > 0:
                    scores[i] += 0.1
        # Sentences from a section the question names ("Crocodile", "Brook") get a nudge.
        for i, (r, _) in enumerate(cands):
            if "entity" in hits[r].ranks:
                scores[i] += 0.08
        ranks = np.array([r for r, _ in cands])
        scores *= 1.0 - 0.06 * ranks  # prefer better-ranked chunks

        if scores.max() < self.min_best:
            return NOT_FOUND
        chosen: list[int] = []
        sent_sims = linear_kernel(m)
        for i in np.argsort(-scores):
            if scores[i] < self.min_score or len(chosen) == self.max_sentences:
                break
            if any(sent_sims[i, j] > 0.35 for j in chosen):
                continue  # same fact already selected
            chosen.append(i)
        if not chosen:
            return NOT_FOUND
        return " ".join(cands[i][1] for i in chosen)


_META_LINE = re.compile(r"^(Saga|Chapters):")
# "Who is Imu?", "What is the Void Century?" -- but not "What is Sanji's dream?"
_DEFINITION_Q = re.compile(
    r"^(who|what)\s+(is|are|was|were)\s+(a\s+|an\s+|the\s+)?(?P<subject>[^?']+?)\s*\??$", re.I)
_PRONOUN = re.compile(r"^(He|She|His|Her)\b")


def _resolve_pronoun(sentence: str, section: str, category: str) -> str:
    """'His bounty is ...' -> "Sanji's bounty is ..." when the section is about one character."""
    if category != "Character" or "," in section or " and " in section:
        return sentence
    m = _PRONOUN.match(sentence)
    if not m:
        return sentence
    name = section.split(",")[0]
    repl = name if m.group(1) in ("He", "She") else f"{name}'s"
    return repl + sentence[m.end():]


class _LLMGenerator:
    name = "llm"

    def __init__(self, model: str):
        self.model: str | None = model
        self.fallback = ExtractiveGenerator()

    def _messages(self, question: str, hits: list[Hit], history: list[dict]) -> list[dict]:
        msgs = [{"role": m["role"], "content": m["content"]}
                for m in (history or [])[-6:] if m.get("role") in ("user", "assistant")]
        msgs.append({"role": "user",
                     "content": f"Context passages:\n\n{build_context(hits)}\n\nQuestion: {question}"})
        return msgs

    def generate(self, question: str, hits: list[Hit], history: list[dict] | None = None,
                 subjects: set[str] | None = None) -> tuple[str, str]:
        if not hits:
            return NOT_FOUND, self.name
        try:
            text = self._call(self._messages(question, hits, history or []))
            if text:
                return text, self.name
        except Exception as exc:  # network/auth errors should not break the chat
            log.warning("LLM call failed (%s); falling back to extractive answer", exc)
        return self.fallback.answer(question, hits, subjects), "extractive-fallback"

    def _call(self, messages: list[dict]) -> str:
        raise NotImplementedError


class OpenAIGenerator(_LLMGenerator):
    """Answers with an OpenAI chat model (default gpt-4.1-mini) from the reranked passages."""

    name = "openai"

    def __init__(self, model: LLMModel, client, temperature: float = 0.2, max_tokens: int = 600):
        super().__init__(model.value)
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages])
        return (resp.choices[0].message.content or "").strip()
