"""Hybrid search over the knowledge index.

Keyword search uses SQLite FTS5 (BM25). Vector search uses sqlite-vec cosine
similarity on summary/abstract embeddings. Results are combined with
reciprocal-rank fusion so each hit carries a transparent explanation of why it
ranked where it did.
"""

from __future__ import annotations

import json
import re
import sqlite3
import struct
from dataclasses import dataclass, field

import numpy as np

from . import index as idx


@dataclass
class Hit:
    paper_id: str
    rowid: int
    title: str
    authors: list[str]
    topic: str
    summary: str
    abstract: str
    pdf_path: str
    added_at: str
    arxiv_id: str | None
    published: str = ""
    score: float = 0.0
    keyword_rank: int | None = None
    vector_rank: int | None = None
    keyword_score: float | None = None  # BM25 (lower = better in SQLite; we negate)
    vector_score: float | None = None  # cosine similarity
    matched_fields: list[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        parts = []
        if self.keyword_rank is not None:
            parts.append(f"kw#{self.keyword_rank}")
        if self.vector_rank is not None and self.vector_score is not None:
            parts.append(f"vec#{self.vector_rank} (cos={self.vector_score:.2f})")
        if self.matched_fields:
            parts.append("fields=" + ",".join(self.matched_fields))
        return " ".join(parts) if parts else "—"


def _sanitize_fts_query(q: str) -> str:
    """Escape FTS5 syntax. We keep alphanumerics + hyphens + quoted phrases."""
    # If the user already used FTS operators (AND/OR/NEAR), leave alone.
    if re.search(r"\b(AND|OR|NOT|NEAR)\b", q):
        return q
    tokens = re.findall(r'"[^"]+"|\S+', q)
    cleaned = []
    for t in tokens:
        if t.startswith('"') and t.endswith('"'):
            cleaned.append(t)
        else:
            # strip anything that would confuse FTS5
            safe = re.sub(r"[^A-Za-z0-9\-]", " ", t).strip()
            if safe:
                cleaned.append(safe)
    return " ".join(cleaned)


def _row_to_hit(row: sqlite3.Row) -> Hit:
    keys = set(row.keys())
    return Hit(
        paper_id=row["paper_id"],
        rowid=row["rowid"],
        title=row["title"],
        authors=json.loads(row["authors"]),
        topic=row["topic"],
        summary=row["summary"],
        abstract=row["abstract"],
        pdf_path=row["pdf_path"],
        added_at=row["added_at"],
        arxiv_id=row["arxiv_id"],
        published=row["published"] if "published" in keys else "",
    )


def keyword_search(conn: sqlite3.Connection, query: str, limit: int = 50) -> list[Hit]:
    """BM25 keyword search. Lower BM25 = better."""
    fts_q = _sanitize_fts_query(query)
    if not fts_q:
        return []
    # bm25() returns lower-is-better; flip sign for a score where higher=better.
    rows = conn.execute(
        """
        SELECT p.*, p.rowid AS rowid, bm25(papers_fts) AS bm25,
               snippet(papers_fts, 0, '', '', '…', 10) AS s_title,
               snippet(papers_fts, 2, '', '', '…', 10) AS s_abs,
               snippet(papers_fts, 3, '', '', '…', 10) AS s_sum,
               snippet(papers_fts, 5, '', '', '…', 10) AS s_notes
          FROM papers_fts f
          JOIN papers p ON p.rowid = f.rowid
         WHERE papers_fts MATCH ?
         ORDER BY bm25 ASC
         LIMIT ?
        """,
        (fts_q, limit),
    ).fetchall()

    hits = []
    for rank, r in enumerate(rows, start=1):
        h = _row_to_hit(r)
        h.keyword_rank = rank
        h.keyword_score = -float(r["bm25"])
        # Infer which fields matched by checking the snippet columns
        terms = [t.lower() for t in re.findall(r"[A-Za-z0-9\-]+", query) if len(t) > 2]
        for field_name, col in (("title", "s_title"), ("abstract", "s_abs"), ("summary", "s_sum"), ("notes", "s_notes")):
            snippet = (r[col] or "").lower()
            if any(t in snippet for t in terms):
                h.matched_fields.append(field_name)
        hits.append(h)
    return hits


def vector_search(conn: sqlite3.Connection, embedding: np.ndarray, limit: int = 50) -> list[Hit]:
    """Cosine similarity via sqlite-vec. `embedding` must be already normalized."""
    blob = struct.pack(f"{len(embedding)}f", *embedding.astype(np.float32).tolist())
    rows = conn.execute(
        """
        SELECT p.*, p.rowid AS rowid, v.distance AS distance
          FROM paper_vectors v
          JOIN papers p ON p.rowid = v.paper_rowid
         WHERE v.embedding MATCH ?
           AND k = ?
         ORDER BY v.distance ASC
        """,
        (blob, limit),
    ).fetchall()
    hits = []
    for rank, r in enumerate(rows, start=1):
        h = _row_to_hit(r)
        h.vector_rank = rank
        # sqlite-vec returns L2 distance on normalized vectors → cos_sim ≈ 1 - dist^2/2.
        dist = float(r["distance"])
        h.vector_score = max(0.0, 1.0 - (dist * dist) / 2.0)
        hits.append(h)
    return hits


def rrf(ranked_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal-rank fusion across multiple ranked hit lists."""
    merged: dict[str, Hit] = {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, start=1):
            existing = merged.get(h.paper_id)
            if existing is None:
                existing = Hit(
                    paper_id=h.paper_id,
                    rowid=h.rowid,
                    title=h.title,
                    authors=h.authors,
                    topic=h.topic,
                    summary=h.summary,
                    abstract=h.abstract,
                    pdf_path=h.pdf_path,
                    added_at=h.added_at,
                    arxiv_id=h.arxiv_id,
                    published=h.published,
                )
                merged[h.paper_id] = existing
            # merge attribution
            if h.keyword_rank is not None:
                existing.keyword_rank = h.keyword_rank
                existing.keyword_score = h.keyword_score
                if h.matched_fields:
                    existing.matched_fields = list(dict.fromkeys(existing.matched_fields + h.matched_fields))
            if h.vector_rank is not None:
                existing.vector_rank = h.vector_rank
                existing.vector_score = h.vector_score
            existing.score += 1.0 / (k + rank)
    return sorted(merged.values(), key=lambda x: x.score, reverse=True)


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    query_embedding: np.ndarray | None,
    topic: str | None = None,
    mode: str = "hybrid",  # "hybrid" | "keyword" | "vector"
    limit: int = 20,
    candidate_pool: int = 50,
) -> list[Hit]:
    """Main search entry point.

    Each result includes attribution (keyword_rank, vector_rank, matched_fields)
    so the caller can show *why* something matched.
    """
    kw_hits: list[Hit] = []
    vec_hits: list[Hit] = []
    if mode in ("hybrid", "keyword"):
        kw_hits = keyword_search(conn, query, limit=candidate_pool)
    if mode in ("hybrid", "vector") and query_embedding is not None:
        vec_hits = vector_search(conn, query_embedding, limit=candidate_pool)

    if mode == "keyword":
        results = kw_hits
        for h in results:
            h.score = h.keyword_score or 0.0
    elif mode == "vector":
        results = vec_hits
        for h in results:
            h.score = h.vector_score or 0.0
    else:
        results = rrf([kw_hits, vec_hits])

    if topic:
        results = [h for h in results if h.topic == topic]
    return results[:limit]


def list_all(
    conn: sqlite3.Connection,
    *,
    topic: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Hit]:
    rows = idx.papers_by_topic(conn, topic) if topic else idx.all_papers(conn)
    return [_row_to_hit(r) for r in rows[offset : offset + limit]]
