"""Notes: read/write markdown files per paper, keep index in sync."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from .config import Config
from .index import update_notes


def note_path(config: Config, paper_id: str) -> Path:
    return config.notes_dir / f"{paper_id}.md"


def read_note(config: Config, paper_id: str) -> str:
    p = note_path(config, paper_id)
    return p.read_text() if p.exists() else ""


def write_note(conn, config: Config, paper_id: str, body: str) -> None:
    p = note_path(config, paper_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body)
    update_notes(conn, paper_id, body)


def append_note(conn, config: Config, paper_id: str, text: str, *, heading: str | None = None) -> None:
    """Append a new section to the note (does not overwrite)."""
    existing = read_note(config, paper_id)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    header = f"\n\n## {heading or ts}\n\n" if existing else f"## {heading or ts}\n\n"
    new_body = existing + header + text.strip() + "\n"
    write_note(conn, config, paper_id, new_body)
