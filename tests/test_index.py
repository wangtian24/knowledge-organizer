"""Tests for index + search round-trip (without embeddings)."""

from __future__ import annotations

from knowledge_organizer.index import all_papers, connect, get_paper, update_notes, upsert_paper
from knowledge_organizer.models import Paper
from knowledge_organizer.search import keyword_search


def _make_paper(pid: str, title: str, abstract: str = "") -> Paper:
    return Paper(
        paper_id=pid,
        title=title,
        authors=["Tester"],
        abstract=abstract,
        summary="",
        topic="uncategorized",
        source="test",
        pdf_path=f"papers/uncategorized/{pid}.pdf",
    )


def test_insert_and_get(tmp_config):
    conn = connect(tmp_config.db_path)
    p = _make_paper("a1", "Self-evolving agents for planning", "We study LLM agents.")
    upsert_paper(conn, p, fulltext="The full text contains the word evolving.", embedding=None)

    row = get_paper(conn, "a1")
    assert row is not None
    assert row["title"] == "Self-evolving agents for planning"
    assert len(all_papers(conn)) == 1


def test_keyword_search_basic(tmp_config):
    conn = connect(tmp_config.db_path)
    upsert_paper(conn, _make_paper("a1", "Self-evolving agents", "evolving llm"), fulltext="", embedding=None)
    upsert_paper(conn, _make_paper("a2", "Routing models", "mixture of experts"), fulltext="", embedding=None)
    hits = keyword_search(conn, "evolving")
    ids = [h.paper_id for h in hits]
    assert "a1" in ids
    assert "a2" not in ids
    assert hits[0].keyword_rank == 1
    assert "title" in hits[0].matched_fields or "abstract" in hits[0].matched_fields


def test_notes_searchable(tmp_config):
    conn = connect(tmp_config.db_path)
    upsert_paper(conn, _make_paper("a1", "Alpha", "foo"), fulltext="", embedding=None)
    update_notes(conn, "a1", "pineapple rhubarb curry")
    hits = keyword_search(conn, "pineapple")
    assert [h.paper_id for h in hits] == ["a1"]
    assert "notes" in hits[0].matched_fields


def test_upsert_replaces(tmp_config):
    conn = connect(tmp_config.db_path)
    upsert_paper(conn, _make_paper("a1", "Old title", "x"), fulltext="", embedding=None)
    upsert_paper(conn, _make_paper("a1", "New title", "x"), fulltext="", embedding=None)
    assert len(all_papers(conn)) == 1
    assert get_paper(conn, "a1")["title"] == "New title"
