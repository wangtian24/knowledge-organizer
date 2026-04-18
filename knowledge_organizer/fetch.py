"""Resolve arxiv / URL inputs, fetch metadata, download PDFs."""

from __future__ import annotations

import hashlib
import html as _html
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse

import feedparser
import httpx

USER_AGENT = "knowledge-organizer/0.1 (+https://github.com/wangtianthu/knowledge-organizer)"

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

    # HuggingFace Papers mirrors arxiv — extract the arxiv id from the path.
    if parsed.netloc in {"huggingface.co", "www.huggingface.co"}:
        m = re.search(r"/papers/([^/?#]+)", parsed.path)
        if m and (ARXIV_ID_RE.fullmatch(m.group(1)) or ARXIV_OLD_ID_RE.fullmatch(m.group(1))):
            aid = m.group(1).split("v")[0]
            return ResolvedInput(arxiv_id=aid, pdf_url=f"https://arxiv.org/pdf/{aid}", source=s)

    # generic URL — used as-is, but ingest will first try to pull metadata from
    # the HTML (citation_* meta tags) and may rewrite this to the publisher's PDF link.
    return ResolvedInput(arxiv_id=None, pdf_url=s, source=s)


def fetch_arxiv_metadata(arxiv_id: str, *, timeout: float = 15.0) -> dict:
    """Query the arxiv API for a single paper's metadata."""
    return fetch_arxiv_metadata_batch([arxiv_id], timeout=timeout).get(arxiv_id, {})


def fetch_arxiv_metadata_batch(
    arxiv_ids: list[str],
    *,
    timeout: float = 30.0,
) -> dict[str, dict]:
    """Fetch metadata for up to ~100 arxiv IDs in a single API call.

    The arxiv API accepts a comma-separated id_list. Much cheaper than one call
    per paper, and far less likely to trip rate limits (HTTP 429).
    Returns {arxiv_id: metadata_dict}. IDs not found are omitted.
    """
    if not arxiv_ids:
        return {}
    url = "http://export.arxiv.org/api/query"
    params = {"id_list": ",".join(arxiv_ids), "max_results": str(len(arxiv_ids))}
    r = httpx.get(url, params=params, timeout=timeout, follow_redirects=True)
    r.raise_for_status()
    feed = feedparser.parse(r.text)

    import re as _re

    out: dict[str, dict] = {}
    for e in feed.entries:
        eid = getattr(e, "id", "") or ""
        m = _re.search(r"abs/([^v/]+)", eid)
        if not m:
            continue
        aid = m.group(1)
        authors = [a.name for a in getattr(e, "authors", [])] or [getattr(e, "author", "")]
        out[aid] = {
            "title": (e.title or "").strip().replace("\n", " "),
            "authors": [a for a in authors if a],
            "abstract": (e.summary or "").strip().replace("\n", " "),
            "arxiv_id": aid,
            "published": getattr(e, "published", ""),
        }
    return out


def fetch_page_metadata(url: str, *, timeout: float = 15.0) -> dict:
    """Fetch an HTML landing page and extract bibliographic metadata.

    Recognises the Google Scholar / Highwire "citation_*" meta tags used by
    arxiv, HuggingFace Papers, NeurIPS, ACL Anthology, IEEE, Nature, Semantic
    Scholar, OpenReview, and many academic publishers. Falls back to Dublin
    Core (dc.*) and OpenGraph (og:*).

    Returns a dict with any of: title, authors (list), abstract, published,
    pdf_url. Returns an empty dict if the URL doesn't serve HTML, or on error.
    """
    try:
        r = httpx.get(url, timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
    except Exception:
        return {}

    ct = r.headers.get("content-type", "").lower()
    body = r.text
    if "html" not in ct and not body.lstrip()[:200].lower().startswith(("<!doctype", "<html")):
        return {}

    def _meta_content(name: str) -> str:
        """First <meta name="NAME" content="…"> (case-insensitive, any attr order)."""
        for pat in (
            rf'<meta[^>]+\bname=["\']{re.escape(name)}["\'][^>]*\bcontent=["\']([^"\']*)["\']',
            rf'<meta[^>]+\bcontent=["\']([^"\']*)["\'][^>]*\bname=["\']{re.escape(name)}["\']',
            rf'<meta[^>]+\bproperty=["\']{re.escape(name)}["\'][^>]*\bcontent=["\']([^"\']*)["\']',
            rf'<meta[^>]+\bcontent=["\']([^"\']*)["\'][^>]*\bproperty=["\']{re.escape(name)}["\']',
        ):
            m = re.search(pat, body, re.IGNORECASE)
            if m:
                return _html.unescape(m.group(1)).strip()
        return ""

    def _meta_all(name: str) -> list[str]:
        """All meta content values matching `name` (for repeatable fields like authors)."""
        pat = rf'<meta[^>]+\bname=["\']{re.escape(name)}["\'][^>]*\bcontent=["\']([^"\']*)["\']'
        hits = re.findall(pat, body, re.IGNORECASE)
        return [_html.unescape(h).strip() for h in hits if h.strip()]

    title = _meta_content("citation_title") or _meta_content("dc.title") or _meta_content("og:title")
    authors = _meta_all("citation_author") or _meta_all("dc.creator") or _meta_all("dc.contributor")
    # Some sites pack authors as "Last, First; Last, First"
    if len(authors) == 1 and ";" in authors[0]:
        authors = [a.strip() for a in authors[0].split(";") if a.strip()]

    abstract = (
        _meta_content("citation_abstract")
        or _meta_content("dc.description")
        or _meta_content("og:description")
        or _meta_content("description")
    )

    published = (
        _meta_content("citation_publication_date")
        or _meta_content("citation_online_date")
        or _meta_content("citation_date")
        or _meta_content("dc.date")
        or _meta_content("article:published_time")
    )

    pdf_url = _meta_content("citation_pdf_url")
    if pdf_url:
        pdf_url = urljoin(str(r.url), pdf_url)

    # Strip HTML fragments some sites include in title/abstract meta
    title = re.sub(r"<[^>]+>", "", title).strip()
    abstract = re.sub(r"<[^>]+>", " ", abstract).strip()

    out = {}
    if title:
        out["title"] = title
    if authors:
        out["authors"] = authors
    if abstract:
        out["abstract"] = abstract
    if published:
        out["published"] = published
    if pdf_url:
        out["pdf_url"] = pdf_url
    return out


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
