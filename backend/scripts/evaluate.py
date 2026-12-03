"""Evaluate each retrieval stage and the answers against eval/questions.json.

Per question:
  recall@candidates  an expected section is among the CANDIDATE_K (30) hybrid-search results
  hit@k (hybrid)     ... among the top k WITHOUT reranking
  hit@k (reranked)   ... among the top k AFTER reranking (what the answer model sees)
  answer match       every expected keyword appears in the answer (case-insensitive)

With no OpenAI key this measures the offline mode (BM25 + TF-IDF, no rerank, extractive).

Usage (from backend/):  python -m scripts.evaluate [-k 5] [-v]
"""
import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.rag.pipeline import RAGPipeline

EVAL_FILE = Path(__file__).resolve().parent.parent / "eval" / "questions.json"


def _found(hits, expected) -> bool:
    return not expected or any(h.chunk.section in expected for h in hits)


def run(k: int | None = None, verbose: bool = False) -> dict:
    rag = RAGPipeline(get_settings())
    k = k or rag.settings.top_k
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    totals = {"recall_candidates": 0, "hit_hybrid": 0, "hit_reranked": 0, "answer": 0}
    for case in cases:
        q, arc, expected = case["question"], case.get("progress_arc"), case.get("sections", [])
        plain = rag.retrieve(q, arc, k, rerank=False)
        res = rag.answer(q, progress_arc=arc, top_k=k)
        ok = {
            "recall_candidates": _found(plain.candidates, expected),
            "hit_hybrid": _found(plain.hits, expected),
            "hit_reranked": _found(res.hits, expected),
            "answer": all(kw.lower() in res.answer.lower() for kw in case["answer_contains"]),
        }
        for key, v in ok.items():
            totals[key] += v
        if verbose or not (ok["hit_reranked"] and ok["answer"]):
            flag = "OK  " if ok["hit_reranked"] and ok["answer"] else "MISS"
            print(f"[{flag}] {q}\n       hybrid top-{k}: {[h.chunk.section for h in plain.hits]}"
                  f"\n       final  top-{k}: {[h.chunk.section for h in res.hits]}"
                  f"\n       answer: {res.answer[:160]}")
    n = len(cases)
    s = rag.settings
    summary = {
        "questions": n,
        f"recall@{s.candidate_k}_candidates": round(totals["recall_candidates"] / n, 3),
        f"hit@{k}_hybrid_only": round(totals["hit_hybrid"] / n, 3),
        f"hit@{k}_after_rerank": round(totals["hit_reranked"] / n, 3),
        "answer_match_rate": round(totals["answer"] / n, 3),
        "semantic_search": rag.retriever.semantic_ranker,
        "reranker": rag.reranker.model or "off",
        "generator": rag.generator.model or rag.generator.name,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=None, help="final passages (default TOP_K)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    run(a.k, a.verbose)
