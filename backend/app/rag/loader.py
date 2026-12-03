"""Turn the knowledge-base PDF into retrievable chunks.

Steps:
1. Extract text page by page with pypdf.
2. Drop running headers/footers and the cover/contents pages.
3. Detect sections: a section starts at the line right before
   "Category: <c> | Spoiler level: <arc>".
4. Split each section into sentences (aware of "Monkey D. Luffy", "Mr. 3", ...).
5. Pack sentences into ~chunk_size character chunks with a one-sentence overlap.
   Each chunk keeps its section title, category, spoiler level and page numbers.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pypdf import PdfReader

from .arcs import arc_index

META_RE = re.compile(r"^Category:\s*(?P<category>.+?)\s*\|\s*Spoiler level:\s*(?P<spoiler>.+?)\s*$")
PART_RE = re.compile(r"^Part \d+:\s*(?P<title>.+)$")
SAGA_RE = re.compile(r"^Saga:\s*(?P<saga>[^.]+)\.\s*Chapters:\s*(?P<chapters>.+?)\.?$")
NOISE_RE = re.compile(r"^(One Piece Knowledge Base|Page \d+)$")

# Words that end with a period but do not end a sentence.
_ABBREV = {"mr", "mrs", "ms", "dr", "st", "no", "vs", "lt", "jr", "sr", "v"}


@dataclass
class Chunk:
    id: str
    section: str
    part: str
    category: str
    spoiler: str
    spoiler_index: int
    page_start: int
    page_end: int
    text: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Section:
    title: str
    part: str
    category: str
    spoiler: str
    lines: list[tuple[int, str]] = field(default_factory=list)  # (page, text)
    meta: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    """Sentence splitter that keeps 'Monkey D. Luffy' and 'Mr. 3' intact."""
    parts: list[str] = []
    start = 0
    for m in re.finditer(r"[.!?]+[\"')\]]*\s+", text):
        end = m.end()
        before = text[start:m.start() + 1].rstrip(".!?\"')]")
        last_word = before.split()[-1] if before.split() else ""
        nxt = text[end:end + 1]
        if text[m.start()] == "." and (
            (len(last_word) == 1 and last_word.isupper())  # initials: "D. Luffy"
            or last_word.lower() in _ABBREV
            or not nxt  # end of text handled below
            or not (nxt.isupper() or nxt.isdigit() or nxt in "\"'(")
        ):
            continue
        parts.append(text[start:end].strip())
        start = end
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def read_sections(pdf_path: str | Path) -> list[_Section]:
    reader = PdfReader(str(pdf_path))
    sections: list[_Section] = []
    part = ""
    pending: list[tuple[int, str]] = []  # lines seen since the last section start

    for page_no, page in enumerate(reader.pages, start=1):
        for raw in (page.extract_text() or "").splitlines():
            line = raw.strip()
            if not line or NOISE_RE.match(line):
                continue
            m = META_RE.match(line)
            if m:
                # The heading is the line just before the meta line. Everything before
                # it belongs to the previous section; before the first section that is
                # the cover and table of contents, which are dropped.
                title = pending.pop()[1] if pending else "Untitled"
                if sections:
                    sections[-1].lines.extend(pending)
                pending = []
                sections.append(_Section(title=title, part=part,
                                         category=m["category"], spoiler=m["spoiler"]))
                continue
            pm = PART_RE.match(line)
            if pm:
                if sections:
                    sections[-1].lines.extend(pending)
                pending = []
                part = pm["title"]
                continue
            pending.append((page_no, line))
    if sections:
        sections[-1].lines.extend(pending)

    for s in sections:
        if s.lines and (sm := SAGA_RE.match(s.lines[0][1])):
            s.meta = {"saga": sm["saga"].strip(), "chapters": sm["chapters"].strip()}
    return sections


def chunk_sections(sections: list[_Section], chunk_size: int = 700,
                   overlap_sentences: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s_i, sec in enumerate(sections):
        # Re-join wrapped lines, remembering which page each sentence starts on.
        text, page_at = "", []
        for page, line in sec.lines:
            if text:
                text += " "
            page_at.append((len(text), page))
            text += line
        sentences, pages, pos = [], [], 0
        for sent in split_sentences(text):
            idx = text.find(sent, pos)
            pos = idx + len(sent) if idx >= 0 else pos
            page = next((p for off, p in reversed(page_at) if off <= max(idx, 0)), page_at[0][1] if page_at else 0)
            sentences.append(sent)
            pages.append(page)

        i, n = 0, 0
        while i < len(sentences):
            j, size = i, 0
            while j < len(sentences) and (size == 0 or size + len(sentences[j]) <= chunk_size):
                size += len(sentences[j]) + 1
                j += 1
            # Never end a chunk on a question (FAQ): keep the answer with it.
            while j < len(sentences) and sentences[j - 1].endswith("?"):
                j += 1
            chunks.append(Chunk(
                id=f"s{s_i:03d}-c{n:02d}",
                section=sec.title, part=sec.part, category=sec.category,
                spoiler=sec.spoiler, spoiler_index=arc_index(sec.spoiler),
                page_start=pages[i], page_end=pages[j - 1],
                text=" ".join(sentences[i:j]), meta=dict(sec.meta),
            ))
            n += 1
            if j >= len(sentences):
                break
            i = max(j - overlap_sentences, i + 1)
    return chunks


def load_chunks(pdf_path: str | Path, chunk_size: int = 700) -> list[Chunk]:
    return chunk_sections(read_sections(pdf_path), chunk_size=chunk_size)
