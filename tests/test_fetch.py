"""Tests for input resolution + slug creation."""

from __future__ import annotations

from knowledge_organizer.fetch import resolve_input, safe_slug


def test_bare_arxiv_id():
    r = resolve_input("2604.15034")
    assert r.arxiv_id == "2604.15034"
    assert r.pdf_url == "https://arxiv.org/pdf/2604.15034"


def test_arxiv_id_with_version():
    r = resolve_input("2604.15034v2")
    assert r.arxiv_id == "2604.15034"
    assert "pdf" in r.pdf_url


def test_arxiv_abs_url():
    r = resolve_input("https://arxiv.org/abs/2604.15034")
    assert r.arxiv_id == "2604.15034"
    assert r.pdf_url == "https://arxiv.org/pdf/2604.15034"


def test_arxiv_pdf_url():
    r = resolve_input("https://arxiv.org/pdf/2401.00001")
    assert r.arxiv_id == "2401.00001"


def test_generic_pdf_url():
    r = resolve_input("https://example.com/papers/foo.pdf")
    assert r.arxiv_id is None
    assert r.pdf_url == "https://example.com/papers/foo.pdf"


def test_huggingface_papers_url():
    r = resolve_input("https://huggingface.co/papers/2604.02176")
    assert r.arxiv_id == "2604.02176"
    assert r.pdf_url == "https://arxiv.org/pdf/2604.02176"


def test_huggingface_papers_url_with_version():
    r = resolve_input("https://huggingface.co/papers/2310.06825v2")
    assert r.arxiv_id == "2310.06825"


def test_page_metadata_parses_citation_tags(tmp_path):
    """Parse a synthetic HTML page that mimics arxiv's citation meta tags."""
    from unittest.mock import patch

    import httpx as _httpx

    from knowledge_organizer.fetch import fetch_page_metadata

    html = """<!doctype html><html><head>
<meta name="citation_title" content="Attention Is All You Need">
<meta name="citation_author" content="Vaswani, Ashish">
<meta name="citation_author" content="Shazeer, Noam">
<meta name="citation_publication_date" content="2017/06/12">
<meta name="citation_abstract" content="The dominant sequence transduction models...">
<meta name="citation_pdf_url" content="/pdf/1706.03762">
</head><body></body></html>"""

    class FakeResp:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = html
        url = "https://arxiv.org/abs/1706.03762"

        def raise_for_status(self): pass

    with patch.object(_httpx, "get", return_value=FakeResp()):
        meta = fetch_page_metadata("https://arxiv.org/abs/1706.03762")

    assert meta["title"] == "Attention Is All You Need"
    assert meta["authors"] == ["Vaswani, Ashish", "Shazeer, Noam"]
    assert meta["abstract"].startswith("The dominant")
    assert meta["published"] == "2017/06/12"
    assert meta["pdf_url"].endswith("/pdf/1706.03762")


def test_page_metadata_returns_empty_on_pdf_content_type():
    """Don't try to parse a PDF as HTML."""
    from unittest.mock import patch

    import httpx as _httpx

    from knowledge_organizer.fetch import fetch_page_metadata

    class FakeResp:
        status_code = 200
        headers = {"content-type": "application/pdf"}
        text = "%PDF-1.4\n..."
        url = "https://example.com/foo.pdf"

        def raise_for_status(self): pass

    with patch.object(_httpx, "get", return_value=FakeResp()):
        assert fetch_page_metadata("https://example.com/foo.pdf") == {}


def test_safe_slug_basic():
    assert safe_slug("Autogenesis: A Self-Evolving Agent Protocol") == "Autogenesis A Self Evolving Agent"


def test_safe_slug_short_title():
    assert safe_slug("Attention Is All You Need") == "Attention Is All You Need"


def test_safe_slug_empty():
    assert safe_slug("") == "untitled"


def test_safe_slug_strips_punctuation():
    assert safe_slug("LLaMA: Open & Efficient Foundation Models") == "LLaMA Open Efficient Foundation Models"
