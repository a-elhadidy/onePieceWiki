"""Build the One Piece knowledge-base PDF from the Markdown sources.

Source format (knowledge_base/source/*.md, read in file-name order):

    # Part title                -> starts a new page, big heading
    ## Section title            -> section heading
    @category: Character        -> section metadata (printed as one line)
    @spoiler: Wano Country      -> spoiler level = latest arc the section reveals
    plain paragraph text        -> body paragraph (blank line separates paragraphs)
    - item                      -> bullet

Every section is printed with a line "Category: X | Spoiler level: Y" right under
its heading. The backend ingestion parses exactly that line, so keep the format.

Usage:  python knowledge_base/build_pdf.py
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, NextPageTemplate, PageBreak, PageTemplate,
    Paragraph, Spacer,
)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = Path(__file__).parent
SRC = HERE / "source"
OUT = HERE / "onepiece_knowledge_base.pdf"

NAVY = colors.HexColor("#0e2a47")
SEA = colors.HexColor("#2f8fa3")
STRAW = colors.HexColor("#c8901a")
GREY = colors.HexColor("#5b6b78")

styles = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=34, leading=40,
                            textColor=NAVY, alignment=TA_CENTER, spaceAfter=18),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=14, leading=20,
                               textColor=GREY, alignment=TA_CENTER),
    "part": ParagraphStyle("part", fontName="Helvetica-Bold", fontSize=24, leading=30,
                           textColor=NAVY, spaceBefore=0, spaceAfter=20),
    "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=15, leading=19,
                              textColor=SEA, spaceBefore=16, spaceAfter=3, keepWithNext=1),
    "meta": ParagraphStyle("meta", fontName="Helvetica-Oblique", fontSize=9, leading=12,
                           textColor=GREY, spaceAfter=8, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=11.5, leading=16.5,
                           spaceAfter=8),
    "bullet": ParagraphStyle("bullet", fontName="Times-Roman", fontSize=11.5, leading=16,
                             leftIndent=14, bulletIndent=2, spaceAfter=3),
    "toc_h": ParagraphStyle("toc_h", fontName="Helvetica-Bold", fontSize=20, leading=26,
                            textColor=NAVY, spaceAfter=14),
}

toc_level0 = ParagraphStyle("toc0", fontName="Helvetica-Bold", fontSize=11, leading=15,
                            spaceBefore=6)
toc_level1 = ParagraphStyle("toc1", fontName="Helvetica", fontSize=9.5, leading=12.5,
                            leftIndent=16)


class KBDoc(BaseDocTemplate):
    def __init__(self, path: str):
        super().__init__(path, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                         topMargin=2.2 * cm, bottomMargin=2.2 * cm,
                         title="One Piece Knowledge Base", author="OnePieceWiki RAG demo",
                         subject="Characters, islands, arcs and lore of One Piece")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame]),
            PageTemplate(id="body", frames=[frame], onPage=self._decorate),
        ])
        self._n = 0

    def beforeDocument(self):
        # multiBuild runs several passes; keys must be identical on every pass
        self._n = 0

    def _decorate(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(GREY)
        canvas.drawString(self.leftMargin, 1.2 * cm, "One Piece Knowledge Base")
        canvas.drawRightString(A4[0] - self.rightMargin, 1.2 * cm, f"Page {doc.page}")
        canvas.setStrokeColor(SEA)
        canvas.setLineWidth(0.6)
        canvas.line(self.leftMargin, A4[1] - 1.5 * cm, A4[0] - self.rightMargin, A4[1] - 1.5 * cm)
        canvas.restoreState()

    def afterFlowable(self, flowable):
        level = getattr(flowable, "_toc_level", None)
        if level is None:
            return
        text = flowable.getPlainText()
        key = f"k{self._n}"
        self._n += 1
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=level == 0)
        self.notify("TOCEntry", (level, text, self.page, key))


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def parse_sources() -> list[dict]:
    """Return a list of blocks: part / section (with meta) / para / bullet."""
    blocks: list[dict] = []
    for path in sorted(SRC.glob("*.md")):
        para: list[str] = []

        def flush():
            if para:
                blocks.append({"kind": "para", "text": " ".join(para)})
                para.clear()

        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                flush()
            elif line.startswith("## "):
                flush()
                blocks.append({"kind": "section", "title": line[3:].strip(), "meta": {}})
            elif line.startswith("# "):
                flush()
                blocks.append({"kind": "part", "title": line[2:].strip()})
            elif m := re.match(r"@(\w+):\s*(.+)", line):
                blocks[-1]["meta"][m.group(1)] = m.group(2).strip()
            elif line.startswith("- "):
                flush()
                blocks.append({"kind": "bullet", "text": line[2:]})
            else:
                para.append(line)
        flush()
    return blocks


def heading(text: str, style: str, level: int) -> Paragraph:
    p = Paragraph(esc(text), styles[style])
    p._toc_level = level
    return p


def build() -> Path:
    blocks = parse_sources()
    story: list = [
        Spacer(1, 6 * cm),
        Paragraph("One Piece", styles["title"]),
        Paragraph("Knowledge Base", styles["title"]),
        Spacer(1, 0.8 * cm),
        Paragraph("The world, the Straw Hat Pirates, major characters, islands,<br/>"
                  "story arcs, Devil Fruits, Haki and lore", styles["subtitle"]),
        Spacer(1, 5 * cm),
        Paragraph("Fan-made study guide for the OnePieceWiki RAG project.<br/>"
                  "Covers the story through the Egghead arc and the start of Elbaf.<br/>"
                  "One Piece is created by Eiichiro Oda.", styles["subtitle"]),
        NextPageTemplate("body"),
        PageBreak(),
        Paragraph("Contents", styles["toc_h"]),
    ]
    toc = TableOfContents()
    toc.levelStyles = [toc_level0, toc_level1]
    story += [toc, PageBreak()]

    first_part = True
    for b in blocks:
        if b["kind"] == "part":
            if not first_part:
                story.append(PageBreak())
            first_part = False
            story.append(heading(b["title"], "part", 0))
        elif b["kind"] == "section":
            meta = b["meta"]
            line = (f"Category: {meta.get('category', 'General')} | "
                    f"Spoiler level: {meta.get('spoiler', 'None')}")
            # heading, meta line and first paragraph are chained with keepWithNext,
            # so a heading never ends a page
            story.append(heading(b["title"], "section", 1))
            story.append(Paragraph(esc(line), styles["meta"]))
        elif b["kind"] == "para":
            story.append(Paragraph(esc(b["text"]), styles["body"]))
        elif b["kind"] == "bullet":
            story.append(Paragraph(esc(b["text"]), styles["bullet"], bulletText="•"))

    doc = KBDoc(str(OUT))
    doc.multiBuild(story)
    return OUT


if __name__ == "__main__":
    out = build()
    from pypdf import PdfReader
    print(f"Wrote {out} ({len(PdfReader(out).pages)} pages)")
