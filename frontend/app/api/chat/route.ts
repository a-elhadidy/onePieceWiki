import { NextRequest, NextResponse } from "next/server";
import { BACKEND_URL, USE_MOCK, type ChatResponse } from "@/lib/backend";

// Browser -> /api/chat (this file) -> FastAPI POST /chat
export async function POST(req: NextRequest) {
  const body = await req.json();

  if (USE_MOCK) {
    await new Promise((r) => setTimeout(r, 600));
    const mock: ChatResponse = {
      answer: `Mock answer (BACKEND_URL=mock). You asked: "${body.question}".`,
      sources: [{
        id: "mock", title: "Monkey D. Luffy", category: "Character", part: "The Straw Hat Pirates",
        page: 11, spoiler: "Egghead", snippet: "Monkey D. Luffy is the main protagonist...", score: 0,
        rerank_score: null,
      }],
      mode: "mock",
      model: null,
      spoiler_limit: body.progress_arc ?? null,
      retrieval: { semantic_search: "mock", candidates: 1, reranked: false, reranker: null, passages: 1 },
    };
    return NextResponse.json(mock);
  }

  try {
    const res = await fetch(`${BACKEND_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "The backend rejected the question.";
      return NextResponse.json({ detail }, { status: res.status });
    }
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      { detail: `Could not reach the backend at ${BACKEND_URL}. Is it running?` },
      { status: 502 },
    );
  }
}
