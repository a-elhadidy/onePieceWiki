"""Draw docs/architecture.png and docs/architecture.svg.

Usage:  python docs/make_diagram.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).parent
NAVY, SEA, STRAW, INK, GREY = "#0e2a47", "#2f8fa3", "#e0a21a", "#12202e", "#5b6b78"
FILL = {"client": "#eef6f5", "front": "#dcefee", "back": "#e3ebf5", "stage": "#ffffff",
        "openai": "#fff1c9", "data": "#f1f1ec"}

fig, ax = plt.subplots(figsize=(16, 12.4), dpi=150)
ax.set_xlim(0, 160)
ax.set_ylim(0, 124)
ax.axis("off")
fig.patch.set_facecolor("white")


def box(x, y, w, h, title, lines=(), kind="stage", title_size=12, line_size=9.4, center=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=FILL[kind], ec=NAVY, lw=1.6))
    tx, ha = (x + w / 2, "center") if center else (x + 1.6, "left")
    ax.text(tx, y + h - 2.0, title, fontsize=title_size, fontweight="bold", color=NAVY,
            va="top", ha=ha)
    for i, line in enumerate(lines):
        ax.text(tx, y + h - 6.6 - i * 3.3, line, fontsize=line_size, color=INK, va="top", ha=ha)


def arrow(x1, y1, x2, y2, color=SEA, lw=2.2, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=lw, ls="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))


def tag(x, y, text, size=9, color=INK, weight="normal"):
    ax.text(x, y, text, fontsize=size, color=color, ha="center", va="center", fontweight=weight,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))


def lane(y, h, label):
    ax.add_patch(FancyBboxPatch((1, y), 158, h, boxstyle="round,pad=0,rounding_size=2",
                                fc="none", ec="#c9d6dd", lw=1, ls=(0, (4, 4))))
    ax.text(3, y + h - 1.4, label, fontsize=10.5, color=GREY, va="top", fontstyle="italic")


ax.text(80, 122.5, "OnePieceWiki: full-stack RAG with hybrid search and reranking", fontsize=18,
        fontweight="bold", color=NAVY, ha="center", va="top")

# ============ 1. request path ============
lane(92, 26, "Online: request path")
box(4, 95, 20, 18, "User", ["Web browser:", "asks a question,", "sets spoiler limit"],
    kind="client")
box(31, 95, 39, 18, "Frontend  (Next.js + React)", [
    "app/page.tsx  chat UI, sources, arc menu",
    "API routes proxy to FastAPI:",
    "/api/chat   /api/arcs   /api/document"], kind="front")
box(77, 95, 41, 18, "Backend  (FastAPI, Python)", [
    "POST /chat    answer + sources + stages",
    "POST /search  candidates + top 5 (debug)",
    "GET /arcs  /document  /health  /docs"], kind="back")
box(125, 95, 32, 18, "OpenAI API", [
    "text-embedding-3-small",
    "gpt-4.1-mini  (rerank)",
    "gpt-4.1-mini  (answer)",
    ], kind="openai")

arrow(24.5, 106, 30.5, 106)
arrow(30.5, 100, 24.5, 100, color=STRAW)
arrow(70.5, 106, 76.5, 106)
arrow(76.5, 100, 70.5, 100, color=STRAW)
tag(73.5, 110.5, "REST / JSON", 8.6)

# ============ 2. RAG pipeline ============
lane(36, 53, "RAG pipeline (app/rag/)")
Y, H = 48, 32  # stage boxes
MID = Y + H / 2

box(4, Y, 22, H, "1  Prepare", ["Follow-up rewrite:", "\"his bounty?\" + the", "previous question", "",
                                "Spoiler filter:", "drop chunks after", "the user's arc"])

# stage 2: hybrid search group
ax.add_patch(FancyBboxPatch((31, 44.5), 31, 39.5, boxstyle="round,pad=0,rounding_size=1.6",
                            fc="#f4f8fa", ec=SEA, lw=1.4, ls=(0, (5, 3))))
ax.text(46.5, 82.6, "2  Hybrid search", fontsize=12, fontweight="bold", color=NAVY,
        ha="center", va="top")
box(33, 63.5, 27, 13, "BM25", ["exact wording: names,", "\"Gomu Gomu no Mi\""], title_size=11)
box(33, 48.5, 27, 13, "Semantic search", ["OpenAI embeddings:", "meaning, \"the rubber guy\""],
    kind="openai", title_size=11)
ax.text(46.5, 46.2, "+ character/place name match", fontsize=8.2, color=GREY, ha="center")

box(67, Y, 23, H, "3  Fuse", ["Reciprocal Rank", "Fusion of both", "rankings", "",
                             "keep the best", "30 candidates"])
box(97, Y, 26, H, "4  Rerank", ["gpt-4.1-mini reads", "question + each", "candidate, scores 0-10",
                               "", "drop scores < 3", "keep top 5", "(max 2 per section)"],
    kind="openai")
box(130, Y, 27, H, "5  Answer", ["gpt-4.1-mini writes", "the answer from the", "5 passages only,",
                                "cites them as [1]..[5]", "", "sources keep their", "PDF page numbers"],
    kind="openai")

arrow(26.5, MID, 30.5, MID)
arrow(62.5, MID, 66.5, MID)
arrow(90.5, MID, 96.5, MID)
arrow(123.5, MID, 129.5, MID)
tag(93.5, MID + 4.5, "30", 10, NAVY, "bold")
tag(126.5, MID + 4.5, "5", 10, NAVY, "bold")

# backend <-> pipeline
arrow(88, 94.5, 15, Y + H + 0.6)
tag(70, 91.1, "question, history, spoiler limit", 8.6)
arrow(143.5, Y + H + 0.6, 108, 94.5, color=STRAW, rad=0.12)
tag(136, 88.2, "answer + sources", 8.6)

# legend
ax.add_patch(FancyBboxPatch((68, 38.4), 4, 2.6, boxstyle="round,pad=0.2", fc=FILL["openai"],
                            ec=NAVY, lw=1))
ax.text(73.5, 39.7, "calls the OpenAI API (runs offline without a key)", fontsize=8.6,
        color=INK, va="center")
for i, (c, t) in enumerate([(SEA, "request / data"), (STRAW, "response")]):
    x = 117 + i * 21
    ax.add_patch(FancyArrowPatch((x, 39.7), (x + 5, 39.7), arrowstyle="-|>", mutation_scale=12,
                                 color=c, lw=2))
    ax.text(x + 6.2, 39.7, t, fontsize=8.6, color=INK, va="center")

# ============ 3. offline ingestion (flows right to left, ending under hybrid search) ============
lane(2, 31, "Offline: knowledge base")
box(134, 5, 23, 20, "Markdown sources", ["knowledge_base/", "source/*.md"], kind="data",
    title_size=11)
box(103, 5, 25, 20, "Knowledge-base PDF", ["50 pages, 123 sections", "tagged with Category",
                                           "and Spoiler level"], kind="data", title_size=11)
box(72, 5, 25, 20, "Ingestion", ["loader.py: pypdf,", "sections + metadata,", "~700-char chunks"],
    kind="data", title_size=11)
box(47, 5, 19, 20, "chunks.json", ["222 chunks,", "BM25 index", "built at startup"], kind="data",
    title_size=11)
box(4, 5, 37, 20, "Embedding cache", ["every chunk embedded once with", "text-embedding-3-small,",
                                      "saved to storage/embeddings_*.npz"], kind="openai", title_size=11)

arrow(133.5, 15, 128.5, 15)
arrow(102.5, 15, 97.5, 15)
arrow(71.5, 15, 66.5, 15)
arrow(46.5, 15, 41.5, 15)
tag(131, 11, "build_pdf.py", 8.2)
tag(100, 11, "ingest.py", 8.2)
arrow(56.5, 25.6, 56.5, 44.2, color=GREY, dashed=True, lw=1.5)
arrow(36.5, 25.6, 36.5, 44.2, color=GREY, dashed=True, lw=1.5)
tag(46.5, 38.6, "loaded at startup", 8.4, GREY)

for ext in ("png", "svg"):
    fig.savefig(OUT / f"architecture.{ext}", bbox_inches="tight", facecolor="white")
print("Wrote", OUT / "architecture.png", "and", OUT / "architecture.svg")
