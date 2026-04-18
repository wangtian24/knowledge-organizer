"""SQLite FTS5 + sqlite-vec index. Schema and CRUD."""

from __future__ import annotations

import json
import sqlite3
import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import sqlite_vec  # type: ignore[import-untyped]

from .models import Paper

EMBED_DIM = 384  # all-MiniLM-L6-v2


SCHEMA = [
    # Primary papers table
    """
    CREATE TABLE IF NOT EXISTS papers (
        paper_id   TEXT PRIMARY KEY,
        title      TEXT NOT NULL,
        authors    TEXT NOT NULL,         -- json array
        abstract   TEXT NOT NULL,
        summary    TEXT NOT NULL,
        topic      TEXT NOT NULL,
        source     TEXT NOT NULL,
        arxiv_id   TEXT,
        added_at   TEXT NOT NULL,
        pdf_path   TEXT NOT NULL,
        fulltext   TEXT NOT NULL,
        notes      TEXT NOT NULL DEFAULT '',
        tags       TEXT NOT NULL DEFAULT '[]',  -- json array
        published  TEXT NOT NULL DEFAULT ''
    );
    """,
    "CREATE INDEX IF NOT EXISTS papers_topic_idx ON papers(topic);",
    "CREATE INDEX IF NOT EXISTS papers_added_idx ON papers(added_at DESC);",
    # FTS5 mirror for keyword search. External-content pattern keeps it in sync.
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
        title, authors, abstract, summary, fulltext, notes, tags,
        content='papers', content_rowid='rowid',
        tokenize='porter unicode61'
    );
    """,
    # Triggers to keep FTS in sync
    """
    CREATE TRIGGER IF NOT EXISTS papers_ai AFTER INSERT ON papers BEGIN
      INSERT INTO papers_fts(rowid, title, authors, abstract, summary, fulltext, notes, tags)
      VALUES (new.rowid, new.title, new.authors, new.abstract, new.summary, new.fulltext, new.notes, new.tags);
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS papers_ad AFTER DELETE ON papers BEGIN
      INSERT INTO papers_fts(papers_fts, rowid, title, authors, abstract, summary, fulltext, notes, tags)
      VALUES ('delete', old.rowid, old.title, old.authors, old.abstract, old.summary, old.fulltext, old.notes, old.tags);
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS papers_au AFTER UPDATE ON papers BEGIN
      INSERT INTO papers_fts(papers_fts, rowid, title, authors, abstract, summary, fulltext, notes, tags)
      VALUES ('delete', old.rowid, old.title, old.authors, old.abstract, old.summary, old.fulltext, old.notes, old.tags);
      INSERT INTO papers_fts(rowid, title, authors, abstract, summary, fulltext, notes, tags)
      VALUES (new.rowid, new.title, new.authors, new.abstract, new.summary, new.fulltext, new.notes, new.tags);
    END;
    """,
    # Vector table. One vector per paper (summary-or-abstract embedding).
    f"""
    CREATE VIRTUAL TABLE IF NOT EXISTS paper_vectors USING vec0(
        paper_rowid INTEGER PRIMARY KEY,
        embedding   FLOAT[{EMBED_DIM}]
    );
    """,
]


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    for stmt in SCHEMA:
        conn.execute(stmt)
    _migrate(conn)
    conn.commit()
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Idempotent in-place migrations for pre-existing DBs."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(papers)")}
    if "published" not in cols:
        conn.execute("ALTER TABLE papers ADD COLUMN published TEXT NOT NULL DEFAULT ''")


def _serialize_vec(vec: np.ndarray) -> bytes:
    """sqlite-vec expects a packed float32 byte string."""
    arr = np.asarray(vec, dtype=np.float32)
    return struct.pack(f"{len(arr)}f", *arr.tolist())


def upsert_paper(
    conn: sqlite3.Connection,
    paper: Paper,
    *,
    fulltext: str,
    embedding: np.ndarray | None,
    notes: str = "",
) -> int:
    """Insert or replace a paper. Returns its rowid."""
    cur = conn.execute(
        """
        INSERT INTO papers (paper_id, title, authors, abstract, summary, topic, source,
                            arxiv_id, added_at, pdf_path, fulltext, notes, tags, published)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(paper_id) DO UPDATE SET
          title=excluded.title, authors=excluded.authors, abstract=excluded.abstract,
          summary=excluded.summary, topic=excluded.topic, source=excluded.source,
          arxiv_id=excluded.arxiv_id, pdf_path=excluded.pdf_path, fulltext=excluded.fulltext,
          notes=excluded.notes, tags=excluded.tags, published=excluded.published
        """,
        (
            paper.paper_id,
            paper.title,
            json.dumps(paper.authors),
            paper.abstract,
            paper.summary,
            paper.topic,
            paper.source,
            paper.arxiv_id,
            paper.added_at,
            paper.pdf_path,
            fulltext,
            notes,
            json.dumps(paper.tags),
            paper.published,
        ),
    )
    # On UPDATE, lastrowid is not set — re-query.
    if cur.lastrowid:
        rowid = cur.lastrowid
    else:
        row = conn.execute("SELECT rowid FROM papers WHERE paper_id = ?", (paper.paper_id,)).fetchone()
        rowid = row["rowid"]

    if embedding is not None:
        conn.execute("DELETE FROM paper_vectors WHERE paper_rowid = ?", (rowid,))
        conn.execute(
            "INSERT INTO paper_vectors(paper_rowid, embedding) VALUES (?, ?)",
            (rowid, _serialize_vec(embedding)),
        )
    conn.commit()
    return rowid


def update_notes(conn: sqlite3.Connection, paper_id: str, notes: str) -> None:
    conn.execute("UPDATE papers SET notes = ? WHERE paper_id = ?", (notes, paper_id))
    conn.commit()


def update_topic(conn: sqlite3.Connection, paper_id: str, topic: str, pdf_path: str) -> None:
    conn.execute(
        "UPDATE papers SET topic = ?, pdf_path = ? WHERE paper_id = ?",
        (topic, pdf_path, paper_id),
    )
    conn.commit()


def delete_paper(conn: sqlite3.Connection, paper_id: str) -> None:
    row = conn.execute("SELECT rowid FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
    if row:
        conn.execute("DELETE FROM paper_vectors WHERE paper_rowid = ?", (row["rowid"],))
        conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        conn.commit()


def get_paper(conn: sqlite3.Connection, paper_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()


def all_papers(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM papers ORDER BY added_at DESC"))


def papers_by_topic(conn: sqlite3.Connection, topic: str) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM papers WHERE topic = ? ORDER BY added_at DESC", (topic,)))


def topic_vectors(conn: sqlite3.Connection) -> dict[str, list[np.ndarray]]:
    """Return {topic: [embeddings...]} for every paper we've indexed."""
    rows = conn.execute(
        """
        SELECT p.topic AS topic, v.embedding AS embedding
          FROM papers p
          JOIN paper_vectors v ON v.paper_rowid = p.rowid
        """
    ).fetchall()
    out: dict[str, list[np.ndarray]] = {}
    for r in rows:
        vec = np.frombuffer(r["embedding"], dtype=np.float32)
        out.setdefault(r["topic"], []).append(vec)
    return out


def paper_ids(conn: sqlite3.Connection) -> set[str]:
    return {r["paper_id"] for r in conn.execute("SELECT paper_id FROM papers")}


def count_papers(conn: sqlite3.Connection, topic: str | None = None) -> int:
    if topic:
        row = conn.execute("SELECT COUNT(*) AS n FROM papers WHERE topic = ?", (topic,)).fetchone()
    else:
        row = conn.execute("SELECT COUNT(*) AS n FROM papers").fetchone()
    return int(row["n"])


def vacuum(conn: sqlite3.Connection) -> None:
    conn.execute("VACUUM")


def iter_all(conn: sqlite3.Connection) -> Iterable[sqlite3.Row]:
    yield from conn.execute("SELECT * FROM papers ORDER BY added_at DESC")
