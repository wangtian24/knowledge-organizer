"""PDF text extraction + metadata heuristics."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf  # type: ignore[import-untyped]

from .fetch import ARXIV_ID_RE, ARXIV_OLD_ID_RE


def extract_text(pdf_path: Path, *, max_pages: int | None = None) -> str:
    """Extract full text from a PDF."""
    doc = pymupdf.open(str(pdf_path))
    try:
        pages = doc if max_pages is None else list(doc)[:max_pages]
        return "\n\n".join(p.get_text("text") for p in pages)
    finally:
        doc.close()


def extract_first_pages(pdf_path: Path, n: int = 2) -> str:
    return extract_text(pdf_path, max_pages=n)


def guess_arxiv_id(text: str, filename: str = "") -> str | None:
    """Sniff an arxiv id out of PDF text or filename."""
    for source in (filename, text[:4000]):
        m = ARXIV_ID_RE.search(source) or ARXIV_OLD_ID_RE.search(source)
        if m:
            return m.group(1)
    return None


def guess_title(text: str) -> str:
    """Best-effort title extraction from first-page text.

    Heuristic: first non-empty line with >=3 words and reasonable length.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:30]:
        wc = len(ln.split())
        if 3 <= wc <= 25 and len(ln) < 200:
            # skip obvious section headers / page numbers
            if re.fullmatch(r"[\d\s\.\-]+", ln):
                continue
            return ln
    return "Untitled"


def guess_abstract(text: str) -> str:
    """Grab the paragraph following the word 'Abstract', up to ~1500 chars."""
    m = re.search(r"(?i)\babstract\b[:\s]*", text)
    if not m:
        # fallback: take the first substantial paragraph
        for para in text.split("\n\n"):
            para = para.strip().replace("\n", " ")
            if 200 <= len(para) <= 2500:
                return para
        return ""
    start = m.end()
    tail = text[start : start + 3000]
    # stop at next section heading or 'Introduction' word
    stop = re.search(r"\n\s*\n|\b(Introduction|1\s+Introduction|1\.\s*Introduction)\b", tail)
    if stop:
        tail = tail[: stop.start()]
    return tail.strip().replace("\n", " ")
