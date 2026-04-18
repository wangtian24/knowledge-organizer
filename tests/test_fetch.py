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


def test_safe_slug_basic():
    assert safe_slug("Autogenesis: A Self-Evolving Agent Protocol") == "Autogenesis A Self Evolving Agent"


def test_safe_slug_short_title():
    assert safe_slug("Attention Is All You Need") == "Attention Is All You Need"


def test_safe_slug_empty():
    assert safe_slug("") == "untitled"


def test_safe_slug_strips_punctuation():
    assert safe_slug("LLaMA: Open & Efficient Foundation Models") == "LLaMA Open Efficient Foundation Models"
