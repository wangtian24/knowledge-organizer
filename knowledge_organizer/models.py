"""Dataclass models shared across modules."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Paper:
    paper_id: str  # arxiv id if available, else "hash_<sha1prefix>"
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    summary: str = ""  # our generated summary
    topic: str = "uncategorized"
    source: str = ""  # original URL
    arxiv_id: str | None = None
    added_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    pdf_path: str = ""  # relative to root, e.g. "papers/llm-agents/Foo - 2604.15034.pdf"
    fulltext_chars: int = 0
    tags: list[str] = field(default_factory=list)
    published: str = ""  # paper's own date (e.g. arxiv submission date), ISO or free-form

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> Paper:
        return cls(**d)

    @classmethod
    def from_json_file(cls, path: Path) -> Paper:
        return cls.from_dict(json.loads(path.read_text()))
