// Server-only helper: the Next.js API routes proxy to FastAPI through this.
export const BACKEND_URL = (process.env.BACKEND_URL ?? "http://localhost:8000").replace(/\/$/, "");
export const USE_MOCK = BACKEND_URL === "mock";

export type Source = {
  id: string;
  title: string;
  category: string;
  part: string;
  page: number;
  spoiler: string;
  snippet: string;
  score: number; // hybrid-search (RRF) score
  rerank_score: number | null; // 0-10 from the reranker
};

export type RetrievalInfo = {
  semantic_search: string; // embedding model, or "tfidf" offline
  candidates: number; // hybrid-search results sent to the reranker
  reranked: boolean;
  reranker: string | null;
  passages: number; // passages the answer model received
};

export type ChatResponse = {
  answer: string;
  sources: Source[];
  mode: string; // "openai" | "extractive" | "extractive-fallback"
  model: string | null; // e.g. "gpt-4.1-mini"
  spoiler_limit: string | null;
  retrieval?: RetrievalInfo;
};

export type Arc = { index: number; name: string; saga: string };

// Used if the backend is unreachable, so the spoiler menu still renders.
export const FALLBACK_ARCS: Arc[] = [
  "Romance Dawn", "Orange Town", "Syrup Village", "Baratie", "Arlong Park", "Loguetown",
  "Reverse Mountain", "Whisky Peak", "Little Garden", "Drum Island", "Alabasta", "Jaya",
  "Skypiea", "Long Ring Long Land", "Water 7", "Enies Lobby", "Post-Enies Lobby",
  "Thriller Bark", "Sabaody Archipelago", "Amazon Lily", "Impel Down", "Marineford",
  "Post-War", "Return to Sabaody", "Fish-Man Island", "Punk Hazard", "Dressrosa", "Zou",
  "Whole Cake Island", "Reverie", "Wano Country", "Egghead", "Elbaf",
].map((name, i) => ({ index: i + 1, name, saga: "" }));
