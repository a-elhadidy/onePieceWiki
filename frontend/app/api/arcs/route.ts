import { NextResponse } from "next/server";
import { BACKEND_URL, FALLBACK_ARCS, USE_MOCK } from "@/lib/backend";

// Browser -> /api/arcs -> FastAPI GET /arcs (falls back to a built-in list)
export async function GET() {
  if (USE_MOCK) return NextResponse.json(FALLBACK_ARCS);
  try {
    const res = await fetch(`${BACKEND_URL}/arcs`, { next: { revalidate: 3600 } });
    if (!res.ok) throw new Error();
    return NextResponse.json(await res.json());
  } catch {
    return NextResponse.json(FALLBACK_ARCS);
  }
}
