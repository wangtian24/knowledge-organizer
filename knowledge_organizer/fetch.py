"""Resolve arxiv / URL inputs, fetch metadata, download PDFs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import feedparser
import httpx

ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
ARXIV_OLD_ID_RE = re.compile(r"([a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?")


@dataclass
class ResolvedInput:
    arxiv_id: str | None
    pdf_url: str
    source: str  # original user input


def resolve_input(user_input: str) -> ResolvedInput:
    """Turn a user-supplied string into a PDF URL and (optionally) an arxiv id.

    Accepts:
      - bare arxiv id (2604.15034, 2604.15034v2)
      - arxiv abs url (https://arxiv.org/abs/2604.15034)
      - arxiv pdf url (https://arxiv.org/pdf/2604.15034 or .pdf)
      - any other https URL that returns a PDF
    """
    s = user_input.strip()

    # bare id
    if ARXIV_ID_RE.fullmatch(s) or ARXIV_OLD_ID_RE.fullmatch(s):
        aid = s.split("v")[0] if "v" in s else s
        return ResolvedInput(arxiv_id=aid, pdf_url=f"https://arxiv.org/pdf/{s}", source=s)

    parsed = urlparse(s)
    if parsed.netloc.endswith("arxiv.org"):
        m = ARXIV_ID_RE.search(parsed.path) or ARXIV_OLD_ID_RE.search(parsed.path)
        if m:
            aid = m.group(1)
            pdf_url = f"https://arxiv.org/pdf/{aid}"
            return ResolvedInput(arxiv_id=aid, pdf_url=pdf_url, source=s)

    # generic URL — just use it as PDF source
    return ResolvedInput(arxiv_id=None, pdf_url=s, source=s)


def fetch_arxiv_metadata(arxiv_id: str, *, timeout: float = 15.0) -> dict:
    """Query the arxiv API for a paper's metadata."""
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    r = httpx.get(url, timeout=timeout, follow_redirects=True)
    r.raise_for_status()
    feed = feedparser.parse(r.text)
    if not feed.entries:
        return {}
    e = feed.entries[0]
    authors = [a.name for a in getattr(e, "authors", [])] or [getattr(e, "author", "")]
    return {
        "title": (e.title or "").strip().replace("\n", " "),
        "authors": [a for a in authors if a],
        "abstract": (e.summary or "").strip().replace("\n", " "),
        "arxiv_id": arxiv_id,
        "published": getattr(e, "published", ""),
    }


def download_pdf(url: str, dest: Path, *, timeout: float = 60.0) -> None:
    """Download `url` to `dest`. Streams to disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)


def content_hash_id(pdf_path: Path, prefix_bytes: int = 50_000) -> str:
    """Stable id for non-arxiv PDFs: sha1 of first N bytes."""
    h = hashlib.sha1()
    with pdf_path.open("rb") as f:
        h.update(f.read(prefix_bytes))
    return f"hash_{h.hexdigest()[:12]}"


def safe_slug(title: str, *, max_words: int = 5) -> str:
    """Turn a title into a filesystem-safe, short slug."""
    words = re.findall(r"[A-Za-z0-9]+", title)
    words = words[:max_words] if words else ["untitled"]
    return " ".join(words)
