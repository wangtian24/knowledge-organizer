"""Batch-import PDFs from existing folders (Documents/Papers, iCloud pspdfkit).

iCloud files may be placeholders — actual name ends with `.icloud` and file size is tiny.
We try to force-download via `brctl download` and wait a few seconds.
"""

from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path

from .config import Config
from .index import connect, paper_ids
from .ingest import ingest_from_path
from .topics import TopicSuggestion

ICLOUD_PLACEHOLDER_SUFFIX = ".icloud"


def _iter_pdfs(sources: Iterable[Path]) -> Iterable[Path]:
    for src in sources:
        src = src.expanduser()
        if not src.exists():
            continue
        for p in src.rglob("*"):
            if p.name.endswith((".pdf", ICLOUD_PLACEHOLDER_SUFFIX)):
                yield p


def _materialize_if_icloud(p: Path, *, timeout: int = 30) -> Path | None:
    """If `p` is an iCloud placeholder, trigger a download and wait. Returns resolved PDF path or None."""
    if p.name.endswith(ICLOUD_PLACEHOLDER_SUFFIX):
        # Original filename has a leading '.' and '.icloud' suffix we must strip:
        # ".foo.pdf.icloud" → "foo.pdf"
        target = p.with_name(p.name.lstrip(".").removesuffix(ICLOUD_PLACEHOLDER_SUFFIX))
        with contextlib.suppress(Exception):
            subprocess.run(["brctl", "download", str(p.parent)], check=False, capture_output=True, timeout=10)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if target.exists() and target.stat().st_size > 10_000:
                return target
            time.sleep(1)
        return None
    return p if p.exists() and p.stat().st_size > 0 else None


def retro_ingest(
    *,
    config: Config,
    sources: list[Path],
    move: bool = False,
    auto_topic: bool = True,
    limit: int | None = None,
    skip_summary: bool = False,
    console=None,
) -> int:
    """Walk `sources`, ingest every PDF not already in the library. Returns count added."""
    conn = connect(config.db_path)
    already = paper_ids(conn)
    conn.close()

    added = 0
    seen: set[str] = set()
    for p in _iter_pdfs(sources):
        if limit and added >= limit:
            break
        real = _materialize_if_icloud(p)
        if not real:
            if console:
                console.print(f"  [yellow]skip[/yellow] iCloud placeholder did not materialize: {p}")
            continue
        key = str(real.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            # We don't know the arxiv id up front — ingest_from_path will try to sniff.
            if console:
                console.print(f"  → [dim]{real.name}[/dim]")

            def chooser(suggestions: list[TopicSuggestion]) -> str:
                if not suggestions:
                    return "uncategorized"
                if auto_topic:
                    best = suggestions[0]
                    # Require a real match; otherwise bucket into uncategorized rather than
                    # jamming it into whatever happened to score highest.
                    if best.score < config.topic_sim_medium:
                        return "uncategorized"
                    return best.topic
                # fall back to first existing
                for s in suggestions:
                    if not s.is_new:
                        return s.topic
                return "uncategorized"

            paper = ingest_from_path(
                config=config,
                pdf_path=real,
                topic_chooser=chooser,
                skip_summary=skip_summary,
                move=move,
            )
            if paper.paper_id in already:
                if console:
                    console.print(f"    [dim]already indexed[/dim] {paper.paper_id}")
                continue
            already.add(paper.paper_id)
            added += 1
            if console:
                console.print(
                    f"    [green]+[/green] {paper.paper_id}  [cyan]{paper.topic}[/cyan]  {paper.title[:60]}"
                )
        except Exception as e:
            if console:
                console.print(f"    [red]fail[/red] {real}: {e}")

    if console:
        console.print(f"\n[green]Retro done:[/green] +{added} papers")
    return added
