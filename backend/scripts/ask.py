"""Ask the RAG system from the terminal, without starting the API.

Usage (from backend/):
    python -m scripts.ask "Who ate the Gomu Gomu no Mi?"
    python -m scripts.ask "Who killed Ace?" --arc Alabasta
"""
import argparse

from app.config import get_settings
from app.rag.pipeline import RAGPipeline

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--arc", default=None, help="latest arc you have seen (spoiler filter)")
    ap.add_argument("-k", "--top-k", type=int, default=None)
    args = ap.parse_args()
    rag = RAGPipeline(get_settings())
    res = rag.answer(args.question, progress_arc=args.arc, top_k=args.top_k)
    print(f"\n{res.answer}\n\n[mode: {res.mode}]  sources:")
    for h in res.hits:
        c = h.chunk
        print(f"  - {c.section} (p.{c.page_start}, spoiler: {c.spoiler}) score={h.score:.4f}")
