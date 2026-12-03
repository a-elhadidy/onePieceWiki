"""Parse the knowledge-base PDF into chunks and save them to storage/chunks.json.

Usage (from backend/):  python -m scripts.ingest
"""
import logging
from collections import Counter

from app.config import get_settings
from app.rag.pipeline import ingest

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = get_settings()
    chunks = ingest(s)
    print(f"{len(chunks)} chunks from {len(set(c.section for c in chunks))} sections")
    for cat, n in Counter(c.category for c in chunks).most_common():
        print(f"  {cat:<12} {n}")
    print(f"Saved to {s.index_dir / 'chunks.json'}")
