"""A deterministic stand-in for the OpenAI client, so tests never touch the network.

- embeddings.create  -> hashed bag-of-words vectors (similar wording = similar vectors)
- chat.completions   -> rerank requests (JSON mode) are scored by word overlap;
                        other requests return a canned answer
"""
from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np

from app.rag.retriever import tokenize

DIM = 256


def _vec(text: str) -> list[float]:
    v = np.zeros(DIM)
    for tok in tokenize(text):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    return v.tolist()


class _Embeddings:
    def __init__(self, owner):
        self.owner = owner

    def create(self, model, input):
        self.owner.embedding_calls.append({"model": model, "n": len(input)})
        data = [SimpleNamespace(index=i, embedding=_vec(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=data)


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kw):
        self.owner.chat_calls.append(kw)
        if kw.get("response_format"):  # reranker
            content = self.owner.rerank_reply or self._score(kw["messages"][-1]["content"])
        else:
            content = self.owner.answer_reply
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    @staticmethod
    def _score(prompt: str) -> str:
        question = prompt.split("\n", 1)[0].removeprefix("Question: ")
        q = set(tokenize(question))
        passages = re.split(r"\n\n\[(\d+)\] ", prompt.split("Passages:", 1)[1])
        scores = []
        for pid, text in zip(passages[1::2], passages[2::2]):
            overlap = len(q & set(tokenize(text))) / max(len(q), 1)
            scores.append({"id": int(pid), "score": round(10 * overlap, 1)})
        return json.dumps({"scores": scores})


class FakeOpenAI:
    def __init__(self, answer_reply="Fake answer [1].", rerank_reply=None):
        self.answer_reply = answer_reply
        self.rerank_reply = rerank_reply  # str or Exception to override the overlap scoring
        self.embedding_calls: list[dict] = []
        self.chat_calls: list[dict] = []
        self.embeddings = _Embeddings(self)
        self.chat = SimpleNamespace(completions=_Completions(self))

    @property
    def rerank_calls(self):
        return [c for c in self.chat_calls if c.get("response_format")]

    @property
    def answer_calls(self):
        return [c for c in self.chat_calls if not c.get("response_format")]
