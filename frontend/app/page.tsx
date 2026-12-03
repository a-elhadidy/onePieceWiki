"use client";

import { useEffect, useRef, useState } from "react";
import type { Arc, ChatResponse, RetrievalInfo, Source } from "@/lib/backend";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  mode?: string;
  model?: string | null;
  retrieval?: RetrievalInfo;
  error?: boolean;
};

function retrievalNote(r?: RetrievalInfo): string {
  if (!r || r.passages === 0) return "";
  const search = r.semantic_search === "tfidf" ? "keyword search" : "hybrid search";
  return r.reranked
    ? ` from ${r.passages} passages (${search}, ${r.candidates} candidates reranked)`
    : ` from ${r.passages} passages (${search})`;
}

function answeredBy(mode: string, model?: string | null): string {
  if (mode === "openai") return `Answered by ${model ?? "the LLM"}`;
  if (mode === "extractive-fallback") return "LLM unavailable, answered from the PDF text";
  if (mode === "extractive") return "Answered from the PDF text (no LLM key set)";
  return `Answered by ${mode}`;
}

const SUGGESTIONS = [
  "Who ate the Gomu Gomu no Mi?",
  "What happened at Marineford?",
  "What is Nami's dream?",
  "Who are the current Four Emperors?",
];

const STORAGE_KEY = "onepiecewiki.progressArc";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [arcs, setArcs] = useState<Arc[]>([]);
  const [arc, setArc] = useState("");
  const [loading, setLoading] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch("/api/arcs").then((r) => r.json()).then(setArcs).catch(() => setArcs([]));
    try {
      setArc(localStorage.getItem(STORAGE_KEY) ?? "");
    } catch {
      /* storage unavailable: start with no spoiler limit */
    }
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  function chooseArc(value: string) {
    setArc(value);
    try {
      localStorage.setItem(STORAGE_KEY, value);
    } catch {
      /* ignore */
    }
  }

  async function send(text: string) {
    const question = text.trim();
    if (!question || loading) return;

    const history = messages
      .filter((m) => !m.error)
      .slice(-6)
      .map(({ role, content }) => ({ role, content }));
    setMessages((m) => [...m, { id: crypto.randomUUID(), role: "user", content: question }]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history, progress_arc: arc || null }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "Request failed.");
      const reply = data as ChatResponse;
      setMessages((m) => [...m, {
        id: crypto.randomUUID(), role: "assistant",
        content: reply.answer, sources: reply.sources, mode: reply.mode, model: reply.model,
        retrieval: reply.retrieval,
      }]);
    } catch (err) {
      const detail = err instanceof Error ? err.message : "";
      setMessages((m) => [...m, {
        id: crypto.randomUUID(), role: "assistant", error: true,
        content: `Couldn't get an answer. ${detail} Check that the backend is running, then try again.`,
      }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="top">
        <h1>OnePieceWiki</h1>
        <label className="progress">
          <span>I've seen up to</span>
          <select value={arc} onChange={(e) => chooseArc(e.target.value)}>
            <option value="">Everything (spoilers OK)</option>
            {arcs.map((a) => (
              <option key={a.name} value={a.name}>{a.index}. {a.name}</option>
            ))}
          </select>
        </label>
      </header>

      <main className="chat" aria-live="polite">
        {messages.length === 0 && (
          <section className="empty">
            <h2>Ask about any character, island or arc.</h2>
            <p className="hint">
              Answers come from a 50-page One Piece knowledge base. Pick how far you've
              watched or read, and anything later stays hidden.
            </p>
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button key={s} onClick={() => send(s)}>{s}</button>
              ))}
            </div>
          </section>
        )}

        {messages.map((m) => (
          <article key={m.id} className={`msg ${m.role}${m.error ? " error" : ""}`}>
            <p>{m.content}</p>
            {m.sources && m.sources.length > 0 && (
              <ul className="sources" aria-label="Sources">
                {m.sources.map((s) => (
                  <li key={s.id}>
                    <a href={`/api/document#page=${s.page}`} target="_blank" rel="noreferrer"
                       title={s.rerank_score != null ? `Relevance ${s.rerank_score}/10: ${s.snippet}` : s.snippet}>
                      {s.title}
                    </a>
                    <span className="page">p. {s.page}</span>
                  </li>
                ))}
              </ul>
            )}
            {m.mode && (
              <span className="mode">{answeredBy(m.mode, m.model)}{retrievalNote(m.retrieval)}</span>
            )}
          </article>
        ))}

        {loading && <div className="msg assistant thinking">Searching the Grand Line…</div>}
        <div ref={endRef} />
      </main>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); send(input); }}>
        <textarea
          value={input}
          rows={1}
          maxLength={1000}
          placeholder="Ask a question about One Piece"
          aria-label="Your question"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); }
          }}
        />
        <button type="submit" disabled={loading || !input.trim()}>Ask</button>
      </form>
    </div>
  );
}
