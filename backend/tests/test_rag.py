import json
import re
from pathlib import Path

from app.rag.arcs import arc_index, arc_list
from app.rag.generator import NOT_FOUND
from app.rag.loader import read_sections, split_sentences

KB_SOURCE = Path(__file__).resolve().parents[2] / "knowledge_base" / "source"


def test_every_source_section_is_found_in_the_pdf(settings):
    expected = [l[3:].strip() for p in sorted(KB_SOURCE.glob("*.md"))
                for l in p.read_text().splitlines() if l.startswith("## ")]
    found = [s.title for s in read_sections(settings.kb_pdf_path)]
    assert found == expected


def test_arc_sections_carry_saga_and_chapters(settings):
    arcs = [s for s in read_sections(settings.kb_pdf_path) if s.category == "Arc"]
    assert len(arcs) == len(arc_list())
    assert arcs[0].meta == {"saga": "East Blue", "chapters": "1 to 7"}


def test_sentence_splitter_keeps_names_together():
    text = "Monkey D. Luffy met Mr. 3 there. Dr. Kureha is old. Is it 10,000 meters? Yes."
    assert split_sentences(text) == ["Monkey D. Luffy met Mr. 3 there.", "Dr. Kureha is old.",
                                     "Is it 10,000 meters?", "Yes."]


def test_arc_index_order_and_aliases():
    assert arc_index(None) == 0
    assert arc_index("Romance Dawn") == 1
    assert arc_index("Wano") == arc_index("Wano Country") > arc_index("Dressrosa")
    assert arc_index("Some Future Arc") == len(arc_list())  # unknown = treat as spoiler


def test_chunks_have_pages_and_metadata(rag):
    assert len(rag.chunks) > 150
    for c in rag.chunks:
        assert c.text and c.section and 1 <= c.page_start <= c.page_end
        assert not re.search(r"Page \d+$", c.text)  # footers stripped


def test_answers_basic_questions(rag):
    assert "Luffy" in rag.answer("Who ate the Gomu Gomu no Mi?").answer
    assert "Akainu" in rag.answer("Who killed Ace?").answer
    assert "All Blue" in rag.answer("What is Sanji's dream?").answer


def test_spoiler_filter_excludes_later_arcs(rag):
    limit = arc_index("Alabasta")
    hits = rag.search("Who killed Ace at Marineford?", top_k=8, progress_arc="Alabasta")
    assert hits and all(h.chunk.spoiler_index <= limit for h in hits)
    assert rag.answer("Who killed Ace?", progress_arc="Alabasta").answer == NOT_FOUND


def test_follow_up_question_uses_history(rag):
    hist = [{"role": "user", "content": "Who is Sanji?"}, {"role": "assistant", "content": "..."}]
    res = rag.answer("What is his bounty?", history=hist)
    assert "Sanji" in res.retrieval_query
    assert "1,032,000,000" in res.answer


def test_off_topic_question_is_not_answered(rag):
    assert rag.answer("What is the capital of Australia?").answer == NOT_FOUND


def test_eval_set_quality(rag):
    cases = json.loads((Path(__file__).resolve().parents[1] / "eval" / "questions.json").read_text())
    hits = sum(any(s in [h.chunk.section for h in rag.answer(c["question"], progress_arc=c.get("progress_arc")).hits]
                   for s in c["sections"]) or not c["sections"] for c in cases)
    assert hits / len(cases) >= 0.9


def test_spoiler_limited_follow_up_does_not_answer_about_someone_else(rag):
    # Sanji's profile is tagged Egghead; at Wano the answer must not be another character's bounty.
    hist = [{"role": "user", "content": "Who is Sanji?"}]
    res = rag.answer("What is his bounty?", history=hist, progress_arc="Wano Country")
    assert res.answer == NOT_FOUND or "Sanji" in res.answer
