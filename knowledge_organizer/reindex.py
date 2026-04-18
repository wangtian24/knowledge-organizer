"""Rebuild the search index from the metadata sidecars + PDFs."""

from __future__ import annotations

import json

from .config import Config
from .embed import embed_one
from .extract import extract_text
from .index import connect, upsert_paper
from .models import Paper
from .notes import read_note


def rebuild_index(config: Config, *, console=None) -> int:
    """Re-read every meta/*.json + pdf + note into a fresh index. Returns count."""
    if config.db_path.exists():
        config.db_path.unlink()
    conn = connect(config.db_path)
    n = 0
    for meta_path in sorted(config.meta_dir.glob("*.json")):
        try:
            paper = Paper.from_dict(json.loads(meta_path.read_text()))
        except Exception as e:
            if console:
                console.print(f"[yellow]skip[/yellow] {meta_path.name}: {e}")
            continue
        pdf = config.root / paper.pdf_path
        fulltext = ""
        if pdf.exists():
            try:
                fulltext = extract_text(pdf)
            except Exception:
                fulltext = ""
        embed_text = " ".join(filter(None, [paper.title, paper.summary or paper.abstract]))[:4000]
        try:
            embedding = embed_one(embed_text, model_name=config.embed_model, cache_dir=config.models_cache_dir)
        except Exception:
            embedding = None
        notes_body = read_note(config, paper.paper_id)
        upsert_paper(conn, paper, fulltext=fulltext, embedding=embedding, notes=notes_body)
        n += 1
        if console:
            console.print(f"  indexed [cyan]{paper.paper_id}[/cyan]  {paper.title[:60]}")
    conn.close()
    if console:
        console.print(f"\n[green]Reindex done:[/green] {n} papers")
    return n
