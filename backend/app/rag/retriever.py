"""Hybrid search: BM25 (exact wording) + semantic search (OpenAI embeddings), fused
with Reciprocal Rank Fusion (RRF) into a list of candidates for the reranker.

    question -> BM25 ranking ------\
             -> embedding ranking --+-> RRF fusion -> top CANDIDATE_K (30) candidates
             -> name-match ranking -/

Why hybrid: One Piece is full of exact names ("Gomu Gomu no Mi", "Onigashima") that
keyword search nails, while questions are often paraphrased ("the rubber guy",
"who saved Luffy from the sea monster?") which only embeddings understand.
Without an API key, TF-IDF stands in for the embedding ranker so everything still runs.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .loader import Chunk

STOPWORDS = set("""a an and are as at be been but by did do does for from had has have he her
him his how i in into is it its me my of on or our she so that the their them then there
these they this to was we were what when where which who whom why will with you your about
tell explain describe happened happen no mi""".split())
_TOKEN_RE = re.compile(r"[a-z0-9]+")


_IRREGULAR = {"ate": "eat", "eaten": "eat", "fought": "fight", "won": "win", "lost": "lose",
              "became": "become", "gave": "give", "met": "meet", "left": "leave", "stole": "steal"}


def stem(tok: str) -> str:
    """Very light stemmer so "dreams"/"dream" and "joined"/"join" match."""
    if tok in _IRREGULAR:
        return _IRREGULAR[tok]
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ied"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    # Single letters ("D." in "Monkey D. Luffy", the "s" of "world's") carry no meaning.
    return [stem(t) for t in _TOKEN_RE.findall(text.lower())
            if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def make_tfidf(**kw) -> TfidfVectorizer:
    """TF-IDF over the same tokens as BM25 (stop words removed, light stemming)."""
    return TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                           ngram_range=(1, 2), sublinear_tf=True, **kw)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                    s[i] += idf * f * (self.k1 + 1) / denom
        return s


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    ranks: dict  # position in each ranker, e.g. {"bm25": 1, "dense": 4}
    rerank_score: float | None = None  # 0-10 from the reranker, when it ran


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], dense=None, weights: dict[str, float] | None = None):
        """`dense` is an EmbeddingIndex; None means offline (TF-IDF replaces it)."""
        self.chunks = chunks
        self.dense = dense
        self.weights = weights or {"bm25": 1.0, "dense": 1.0, "tfidf": 1.0, "entity": 0.6}
        # Section title is repeated so it weighs in like a heading would.
        docs = [f"{c.section}. {c.section}. {c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(d) for d in docs])
        self.tfidf = make_tfidf()
        self.doc_vecs = self.tfidf.fit_transform(docs)
        self.entities = [_entity_tokens(c.section) for c in chunks]
        # Names of characters and places, used to check an answer is about the right subject.
        self.names = set().union(*(_entity_tokens(c.section) for c in chunks
                                   if c.category in ("Character", "Island"))) - _NOT_NAMES

    @property
    def semantic_ranker(self) -> str:
        return "dense" if self.dense is not None else "tfidf"

    def named_subjects(self, query: str) -> set[str]:
        """Character/place name tokens mentioned in the query, e.g. {"sanji"}."""
        return set(tokenize(query)) & self.names

    def _entity_scores(self, query: str) -> np.ndarray:
        """> 0 when the question names the subject of a section (e.g. "Crocodile")."""
        q = set(tokenize(query))
        # Weighted by rarity, so "Chopper" counts for more than "Straw Hat".
        return np.array([sum(self.bm25.idf.get(t, 0.0) for t in ents & q)
                         for ents in self.entities])

    def _rankers(self, query: str) -> dict[str, np.ndarray]:
        rankers = {"bm25": self.bm25.scores(tokenize(query))}
        if self.dense is not None:
            rankers["dense"] = self.dense.scores(query)
        else:
            rankers["tfidf"] = linear_kernel(self.tfidf.transform([query]), self.doc_vecs).ravel()
        rankers["entity"] = self._entity_scores(query)
        return rankers

    def candidates(self, query: str, n: int = 30, max_spoiler: int | None = None,
                   rrf_k: int = 60) -> list[Hit]:
        """Hybrid search: the top `n` chunks by fused rank, best first."""
        allowed = np.array([max_spoiler is None or c.spoiler_index <= max_spoiler
                            for c in self.chunks])
        if not allowed.any():
            return []
        fused = np.zeros(len(self.chunks))
        ranks_per_chunk: list[dict] = [{} for _ in self.chunks]
        for name, scores in self._rankers(query).items():
            scores = np.where(allowed, scores, -np.inf)
            order = np.argsort(-scores, kind="stable")
            for rank, idx in enumerate(order):
                if not np.isfinite(scores[idx]) or scores[idx] <= 0:
                    break  # ranker has no opinion about the rest
                fused[idx] += self.weights.get(name, 1.0) / (rrf_k + rank + 1)
                ranks_per_chunk[idx][name] = rank + 1

        # A section's opening chunk usually summarizes it; give it a small prior.
        fused *= np.array([1.1 if c.id.endswith("-c00") else 1.0 for c in self.chunks])
        order = [i for i in np.argsort(-fused, kind="stable") if fused[i] > 0 and allowed[i]][:n]
        return [Hit(self.chunks[i], float(fused[i]), ranks_per_chunk[i]) for i in order]

    def search(self, query: str, top_k: int = 5, max_spoiler: int | None = None,
               max_per_section: int = 2) -> list[Hit]:
        """Hybrid search without reranking (used offline and for comparisons)."""
        return diversify(self.candidates(query, max(top_k * 6, 30), max_spoiler),
                         top_k, max_per_section)


def diversify(hits: list[Hit], top_k: int, max_per_section: int = 2) -> list[Hit]:
    """Keep the order, but at most `max_per_section` chunks from one section."""
    picked, per_section = [], Counter()
    for h in hits:
        if len(picked) == top_k:
            break
        if per_section[h.chunk.section] < max_per_section:
            per_section[h.chunk.section] += 1
            picked.append(h)
    return picked


_GENERIC = set(tokenize("""arc island islands kingdom pirates pirate village town country world
government devil fruits fruit faq crew overview story part great structure sagas common terms
key events timeline glossary questions powers fights lore ancient weapons generation""")) | {"the", "and"}


# Title words that are ordinary English rather than names ("Impel Down", "Water 7").
_NOT_NAMES = {"king", "god", "valley", "grand", "fleet", "five", "elder", "worst", "monkey",
              "clown", "dawn", "big", "new", "down", "little", "water", "whole", "cake",
              "orange", "peak", "mountain", "reverse", "man", "shell", "garden", "twin", "cape",
              "tale", "laugh", "rock", "silver", "lily", "triangle", "bark", "mary"}


def _entity_tokens(title: str) -> set[str]:
    """Distinctive name tokens of a section title: 'Roronoa Zoro' -> {'roronoa', 'zoro'}."""
    title = re.sub(r"\(.*?\)", " ", title)
    return {t for t in tokenize(title) if t not in _GENERIC and len(t) >= 3}
