import { BACKEND_URL, USE_MOCK } from "@/lib/backend";

// Browser -> /api/document -> FastAPI GET /document (the knowledge-base PDF).
// Source links use /api/document#page=N so the PDF opens at the cited page.
export async function GET() {
  if (USE_MOCK) return new Response("No document in mock mode.", { status: 404 });
  try {
    const res = await fetch(`${BACKEND_URL}/document`, { cache: "no-store" });
    if (!res.ok || !res.body) return new Response("Document not available.", { status: res.status || 502 });
    return new Response(res.body, {
      headers: {
        "Content-Type": "application/pdf",
        "Content-Disposition": 'inline; filename="onepiece_knowledge_base.pdf"',
      },
    });
  } catch {
    return new Response(`Could not reach the backend at ${BACKEND_URL}.`, { status: 502 });
  }
}
