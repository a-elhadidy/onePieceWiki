# OnePieceWiki: a full-stack RAG system for One Piece

Ask anything about One Piece (characters, islands, Devil Fruits, story arcs) and get an
answer grounded in a 50-page knowledge-base PDF, with clickable sources that open the PDF
at the cited page. A spoiler filter hides anything past the arc you have reached.

- **Frontend:** Next.js 15 + React 19 chat UI
- **Backend:** FastAPI (Python) REST API
- **RAG:** hybrid search (BM25 for exact wording + OpenAI embeddings for meaning, fused with
  Reciprocal Rank Fusion) returns the top 30 candidates; an LLM reranker (`gpt-4.1-mini`)
  scores them and keeps the best 5; the answer model (`gpt-4.1-mini`) writes the answer from
  those 5 only and cites them. All three models are enums you can switch in `.env`.

![Architecture](docs/architecture.png)

---

## Project structure

```
onePieceWiki/
├── knowledge_base/
│   ├── source/*.md                    # the knowledge base, written as Markdown
│   ├── build_pdf.py                   # Markdown -> PDF (reportlab)
│   └── onepiece_knowledge_base.pdf    # 50 pages, 123 sections  <- what the RAG reads
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app and routes
│   │   ├── schemas.py                 # Pydantic request/response models
│   │   ├── config.py                  # settings from environment / .env
│   │   └── rag/
│   │       ├── loader.py              # PDF -> sections -> chunks (with metadata)
│   │       ├── embeddings.py          # OpenAI embedding index, cached on disk
│   │       ├── retriever.py           # hybrid search: BM25 + embeddings, RRF -> candidates
│   │       ├── reranker.py            # LLM reranker: 30 candidates -> scores 0-10
│   │       ├── generator.py           # answer model + offline extractive fallback
│   │       ├── models.py              # LLMModel / EmbeddingModel enums
│   │       ├── openai_client.py       # one shared OpenAI client
│   │       ├── pipeline.py            # ingest + the 5 answer stages
│   │       └── arcs.py                # arc order for the spoiler filter
│   ├── scripts/                       # ingest.py, ask.py, evaluate.py
│   ├── eval/questions.json            # 25 test questions with expected answers
│   ├── tests/                         # pytest suite (with a fake OpenAI client)
│   ├── requirements.txt
│   ├── .env                           # your settings: paste OPENAI_API_KEY here
│   ├── .env.example
│   └── Dockerfile
├── frontend/
│   ├── app/page.tsx                   # React chat UI
│   ├── app/api/{chat,arcs,document}/  # Next.js routes that proxy to FastAPI
│   ├── lib/backend.ts                 # shared types + backend URL
│   └── Dockerfile
├── docs/
│   ├── architecture.png / .svg        # the diagram above
│   └── make_diagram.py
└── docker-compose.yml
```

---

## Quick start

You need **Python 3.10+** and **Node.js 18.18+** (20 or 22 recommended).

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# create backend/.env (Windows: copy .env.example .env) and set your key:
#   OPENAI_API_KEY=sk-...

python -m scripts.ingest             # parse the PDF into storage/chunks.json
uvicorn app.main:app --reload --port 8000
```

On the first start with a key, every chunk is embedded once (about 222 short texts with
`text-embedding-3-small`, a fraction of a cent) and saved to `storage/embeddings_*.npz`.
Later starts load the cache. The log line shows what is active:

```
RAG ready: 222 chunks | hybrid search: bm25 + text-embedding-3-small | rerank: gpt-4.1-mini | answers: gpt-4.1-mini
```

Open http://localhost:8000/docs for the Swagger UI, and http://localhost:8000/health to see
the active models.

Until you add a real key, the backend still works offline: TF-IDF stands in for embeddings,
reranking is skipped, and answers are the best sentences from the PDF. Restart after adding
the key.

Try it from the terminal without the API:

```bash
python -m scripts.ask "Who ate the Gomu Gomu no Mi?"
python -m scripts.ask "Who killed Ace?" --arc Alabasta     # spoiler-limited
```

### 2. Frontend (Next.js)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. The frontend talks to `http://localhost:8000` by default; to change
it, create `frontend/.env.local` with `BACKEND_URL=...` (see `.env.local.example`). Under each
answer the UI shows which model answered and how many candidates were reranked.

### Or with Docker

```bash
docker compose up --build
```

Frontend on http://localhost:3000, backend on http://localhost:8000. Put your OpenAI key in
`backend/.env` first.

---

## How the RAG works

```mermaid
flowchart LR
    Q[Question + history] --> P[1 Prepare<br/>follow-up rewrite<br/>spoiler filter]
    P --> B[2a BM25<br/>exact wording]
    P --> E[2b Embeddings<br/>meaning]
    B --> F[3 RRF fusion<br/>top 30 candidates]
    E --> F
    F --> R[4 LLM rerank<br/>scores 0-10<br/>top 5]
    R --> G[5 Answer model<br/>cites 1..5]
    G --> A[Answer + sources]
```

**Knowledge base and ingestion.** The content lives in `knowledge_base/source/*.md` and is
compiled to the PDF by `build_pdf.py`. Every section starts with a line like
`Category: Character | Spoiler level: Wano Country`; the spoiler level names the latest arc
whose events the section reveals. `loader.py` extracts the text with pypdf, finds the sections
from those lines, splits them into sentences (careful with "Monkey D. Luffy" and "Mr. 3"), and
packs them into ~700-character chunks with a one-sentence overlap. Result: 222 chunks, each
with its section, category, spoiler level and page number.

**1. Prepare** (`pipeline.py`). A follow-up with a pronoun ("what is *his* bounty?") is
expanded with the previous user question. Chunks tagged with an arc later than the user's
spoiler limit are removed before any ranking, so they can never reach the answer.

**2. Hybrid search** (`retriever.py`, `embeddings.py`). Every chunk is ranked twice:

- **BM25** on stemmed keywords finds exact wording: names like "Gomu Gomu no Mi",
  "Onigashima", "Akainu".
- **Semantic search** with OpenAI embeddings (`text-embedding-3-small`) finds meaning:
  "the rubber guy", "who saved Luffy from the sea monster?". The question is embedded once
  per request and compared with the cached chunk vectors by cosine similarity.

A small third signal boosts a section when the question names its subject ("Crocodile",
"Chopper"), weighted by how rare the name is.

**3. Fusion** (`retriever.py`). The rankings are combined with Reciprocal Rank Fusion: each
chunk gets `1 / (60 + rank)` from every ranker, summed. RRF uses positions rather than raw
scores, so BM25 scores and cosine similarities don't need to be on the same scale. The best
`CANDIDATE_K` (30) chunks become the candidates.

**4. Reranking** (`reranker.py`). Hybrid search judges each chunk on its own; the reranker
reads the question together with each candidate. All 30 candidates go to `gpt-4.1-mini` in one
JSON-mode call, which scores each from 0 (not useful) to 10 (directly answers it). Candidates
below `MIN_RERANK_SCORE` (3) are dropped, the rest are sorted by score, and the best `TOP_K`
(5) are kept, at most 2 per section so one long section can't crowd out the rest. If the
rerank call fails, the hybrid-search order is used and the chat keeps working.

**5. Answer** (`generator.py`). Only the 5 reranked passages (about 900 tokens) go to the
answer model, numbered `[1]`..`[5]`, with the last few chat turns. The system prompt tells it
to answer only from those passages, cite them, and say so when they don't contain the answer.
If reranking dropped every candidate (for example an off-topic question), the answer model is
not called at all.

**Cost per question** with the defaults: one embedding call for the question, one rerank call
(~5-6k input tokens for 30 passages) and one answer call (~1k input tokens), all on
`gpt-4.1-mini`.

**Offline mode** (no key): TF-IDF replaces embeddings in hybrid search, reranking is skipped,
and the extractive generator returns the best two or three sentences from the top passages.
The same extractive answer is used automatically if an answer-model call fails
(`mode: "extractive-fallback"`).

---

## Configuration

All settings are environment variables, read from `backend/.env`.

| Variable | Default | What it does |
|---|---|---|
| `OPENAI_API_KEY` | placeholder | Your OpenAI key. While it's the placeholder, everything runs offline. |
| `OPENAI_BASE_URL` | empty | For OpenAI-compatible endpoints (Vocareum, Azure, local servers). |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Semantic-search model, from the `EmbeddingModel` enum. |
| `CANDIDATE_K` | `30` | Hybrid-search results sent to the reranker. |
| `RERANK` | `true` | Turn reranking on or off. |
| `RERANK_MODEL` | `gpt-4.1-mini` | Reranking model, from the `LLMModel` enum. |
| `MIN_RERANK_SCORE` | `3` | Reranked passages below this score (0-10) are dropped. |
| `TOP_K` | `5` | Passages the answer model receives. |
| `MAX_PER_SECTION` | `2` | Max passages from one section in the final `TOP_K`. |
| `LLM_PROVIDER` | `openai` | `openai`: the LLM writes answers. `extractive`: never call the answer model. |
| `OPENAI_MODEL` | `gpt-4.1-mini` | Answer model, from the `LLMModel` enum. |
| `LLM_TEMPERATURE` | `0.2` | Lower is more factual. |
| `LLM_MAX_TOKENS` | `600` | Maximum answer length. |
| `CHUNK_SIZE` | `700` | Target chunk length in characters. Changing it re-ingests and re-embeds. |
| `KB_PDF_PATH` | `../knowledge_base/onepiece_knowledge_base.pdf` | The PDF to index. |
| `INDEX_DIR` | `backend/storage` | Where `chunks.json` and the embedding cache are written. |
| `CORS_ORIGINS` | `http://localhost:3000` | Origins allowed to call the API from a browser. |

### Changing models

All models are enums in `backend/app/rag/models.py`:

```python
class LLMModel(str, Enum):          # used by OPENAI_MODEL and RERANK_MODEL
    GPT_4_1_MINI = "gpt-4.1-mini"   # default for both
    GPT_4_1 = "gpt-4.1"
    GPT_4_1_NANO = "gpt-4.1-nano"
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"

class EmbeddingModel(str, Enum):    # used by EMBEDDING_MODEL
    TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"   # default
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    TEXT_EMBEDDING_ADA_002 = "text-embedding-ada-002"
```

- **Switch a model:** set e.g. `OPENAI_MODEL=gpt-4.1` or `RERANK_MODEL=gpt-4.1-nano` in
  `backend/.env` and restart. A typo stops startup with the list of valid values.
- **Change a default:** edit `DEFAULT_MODEL`, `DEFAULT_RERANK_MODEL` or
  `DEFAULT_EMBEDDING_MODEL`.
- **Add a model:** add one line to the enum, e.g. `GPT_5_MINI = "gpt-5-mini"`.

Changing `EMBEDDING_MODEL` re-embeds the chunks on the next start (each model gets its own
cache file). `GET /health` lists every enum value under `available_models`.

---

## REST API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Answer a question; returns the answer, sources and what each stage did |
| `POST` | `/search` | Every retrieval stage without answering: the 30 candidates and the final top 5 |
| `GET` | `/arcs` | The 33 arcs in story order, for the spoiler menu |
| `GET` | `/document` | The knowledge-base PDF |
| `GET` | `/health` | Status, active models and retrieval settings |

**POST /chat**

```bash
curl -s localhost:8000/chat -H 'Content-Type: application/json' -d '{
  "question": "What is his bounty?",
  "history": [{"role": "user", "content": "Who is Sanji?"}]
}'
```

```json
{
  "answer": "Sanji's bounty is 1,032,000,000 Berries [1].",
  "sources": [
    {"id": "s014-c00", "title": "Sanji", "category": "Character", "part": "The Straw Hat Pirates",
     "page": 14, "spoiler": "Egghead", "snippet": "...", "score": 0.0626, "rerank_score": 10.0}
  ],
  "mode": "openai",
  "model": "gpt-4.1-mini",
  "spoiler_limit": null,
  "retrieval": {"semantic_search": "text-embedding-3-small", "candidates": 30,
                "reranked": true, "reranker": "gpt-4.1-mini", "passages": 5}
}
```

| Field | Meaning |
|---|---|
| `question` | 1-1000 characters |
| `history` | Previous turns (up to 20). Used to resolve follow-ups like "his", and passed to the LLM. |
| `progress_arc` | Latest arc the user has seen. Sections tagged with a later arc are never retrieved. |
| `top_k` | Optional override of `TOP_K` (1-10). |
| `sources[].score` | Hybrid-search (RRF) score. |
| `sources[].rerank_score` | Reranker relevance, 0-10 (null when reranking is off). |
| `mode` | `openai` normally; `extractive` offline; `extractive-fallback` if the answer call failed. |
| `retrieval` | What the pipeline did: semantic model, candidates, whether it reranked, passages used. |

**POST /search** takes `{"query": "...", "progress_arc": null, "top_k": 5, "rerank": true}` and
returns `{"reranked": true, "candidates": [...30], "results": [...5]}`. Each hit includes its
position in each ranker (`"ranks": {"bm25": 3, "dense": 1}`) and its `rerank_score`. Use it to
see why a question retrieved what it did, or send `"rerank": false` to compare.

The browser never calls FastAPI directly: it calls `/api/chat`, `/api/arcs` and
`/api/document` on the Next.js server, which forward to the backend. That keeps the backend
address private and avoids CORS setup.

---

## Testing and evaluation

```bash
cd backend
pytest                             # 28 tests; OpenAI is replaced by a fake client
python -m scripts.evaluate -v      # 25 questions in eval/questions.json
```

The tests never call OpenAI. `tests/fake_openai.py` stands in for embeddings, the reranker and
the answer model, so the tests check the whole flow: 30 candidates come from both BM25 and
embeddings, one rerank call covers all 30, only the top 5 reach the answer model, embeddings
are cached between restarts, irrelevant candidates are dropped, and every failure falls back
cleanly.

The evaluation reports each stage separately, so you can see what reranking adds:

| Metric | What it measures |
|---|---|
| `recall@30_candidates` | An expected section is among the 30 hybrid-search candidates |
| `hit@5_hybrid_only` | ... among the top 5 without reranking |
| `hit@5_after_rerank` | ... among the top 5 the answer model actually sees |
| `answer_match_rate` | The answer contains the expected facts |

Results in offline mode (no key: BM25 + TF-IDF, no reranking, extractive answers):

| Metric | Score |
|---|---|
| recall@30 | 25/25 (100%) |
| hit@5 | 25/25 (100%) |
| answer match | 23/25 (92%) |

Run it again once your key is in `.env` to measure the full pipeline. The question set is
small and was used while tuning, so treat the numbers as a regression check rather than a
benchmark. Add harder, paraphrased questions to `eval/questions.json` to see where embeddings
and reranking help most.

---

## Editing the knowledge base

1. Edit or add files in `knowledge_base/source/`. Format:

   ```markdown
   # Part 9: New Part Title          <- new page in the PDF
   ## Section Title
   @category: Character
   @spoiler: Wano Country            <- must be an arc name from app/rag/arcs.py, or None
   Paragraph text. A blank line starts a new paragraph.
   - a bullet point
   ```

2. Rebuild the PDF: `python knowledge_base/build_pdf.py` (needs `reportlab`).
3. Restart the backend. It notices the new PDF, re-ingests, and re-embeds the chunks.

You can also point `KB_PDF_PATH` at another PDF. Sections are detected from the
`Category: ... | Spoiler level: ...` lines, so another PDF needs those lines, or a change to
`loader.py`.

---

## Limitations and next steps

- **Spoiler tags are per section.** A character profile tagged "Egghead" is hidden entirely
  from someone at "Arlong Park", even its early-story parts. Tagging per paragraph would be
  finer.
- **Vectors live in memory.** That's ideal for 222 chunks. For thousands of documents, move
  the embeddings to a vector database (Chroma, Qdrant, pgvector) and keep the same stages.
- **The LLM reranker adds one call per question** (~1 s). A dedicated reranking model, such as
  a local cross-encoder or a hosted rerank API, would be faster and cheaper at scale.
- **No streaming yet.** Answers arrive in one piece; Server-Sent Events from FastAPI through
  the Next.js route would let them appear word by word.
- **The knowledge base is a fan-written summary** and may contain mistakes or omissions. The
  Elbaf arc is ongoing and only briefly covered.

---

One Piece is created by Eiichiro Oda and published by Shueisha; the anime is produced by
Toei Animation. This is a non-commercial fan project for learning about RAG systems.
