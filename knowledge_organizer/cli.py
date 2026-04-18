"""`knowledge` CLI — typer entry point."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from . import notes as notes_mod
from . import search as search_mod
from .config import Topic, load_config
from .embed import embed_one
from .index import connect, get_paper, update_topic
from .ingest import ingest_from_url_or_id
from .topics import TopicSuggestion, suggest_topics

app = typer.Typer(
    add_completion=False,
    help="Personal paper + knowledge manager. Download, organize, search, and take notes.",
    no_args_is_help=True,
)
console = Console()


# ─────────────────────────────── get ────────────────────────────────

@app.command()
def get(
    input: Annotated[str, typer.Argument(help="arxiv id, arxiv URL, or any PDF URL")],
    topic: Annotated[str | None, typer.Option("--topic", "-t", help="Force a topic (skip interactive picker)")] = None,
    auto: Annotated[bool, typer.Option("--auto", help="Pick the top-scoring topic suggestion automatically")] = False,
    no_summary: Annotated[bool, typer.Option("--no-summary", help="Skip LLM summary generation")] = False,
) -> None:
    """Download a paper by arxiv id / URL and index it."""
    config = load_config()

    def chooser(suggestions: list[TopicSuggestion], *, paper_ctx: dict | None = None) -> str:
        if topic:
            return topic
        if auto:
            return suggestions[0].topic if suggestions else "uncategorized"
        _render_paper_header(paper_ctx or {})
        return _interactive_pick(suggestions, config=config)

    console.print(f"[dim]Fetching[/dim] {input}")
    paper = ingest_from_url_or_id(
        config=config,
        user_input=input,
        topic_chooser=chooser,
        skip_summary=no_summary,
    )
    _print_paper_card(paper, config.root)


# ─────────────────────────────── find ───────────────────────────────

@app.command()
def find(
    query: Annotated[str | None, typer.Argument(help="Search query")] = None,
    topic: Annotated[str | None, typer.Option("--topic", "-t")] = None,
    mode: Annotated[str, typer.Option("--mode", "-m", help="hybrid | keyword | vector")] = "hybrid",
    limit: Annotated[int, typer.Option("--limit", "-n")] = 20,
    open_top: Annotated[bool, typer.Option("--open", help="Open the top hit in Preview")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON")] = False,
) -> None:
    """Search the library."""
    config = load_config()
    conn = connect(config.db_path)

    if not query:
        hits = search_mod.list_all(conn, topic=topic, limit=limit)
    else:
        q_emb = None
        if mode in ("hybrid", "vector"):
            try:
                q_emb = embed_one(query, model_name=config.embed_model, cache_dir=config.models_cache_dir)
            except Exception as e:
                console.print(f"[yellow]warn:[/yellow] embedding failed, falling back to keyword: {e}")
                mode = "keyword"
        hits = search_mod.hybrid_search(
            conn, query, query_embedding=q_emb, topic=topic, mode=mode, limit=limit
        )

    if json_out:
        payload = [
            {
                "paper_id": h.paper_id,
                "title": h.title,
                "authors": h.authors,
                "topic": h.topic,
                "pdf_path": h.pdf_path,
                "score": h.score,
                "keyword_rank": h.keyword_rank,
                "vector_rank": h.vector_rank,
                "vector_score": h.vector_score,
                "matched_fields": h.matched_fields,
                "summary": h.summary,
            }
            for h in hits
        ]
        console.print_json(data=payload)
        return

    if not hits:
        console.print("[yellow]No results.[/yellow]")
        return

    table = Table(show_lines=False, pad_edge=False, title=f"{len(hits)} result(s)")
    table.add_column("#", style="dim", width=3)
    table.add_column("Title", style="bold")
    table.add_column("Topic", style="cyan")
    table.add_column("ID", style="dim")
    table.add_column("Why", style="magenta")
    for i, h in enumerate(hits, start=1):
        table.add_row(str(i), h.title[:80], h.topic, h.paper_id, h.reason)
    console.print(table)

    if open_top and hits:
        _open_file(Path(config.root) / hits[0].pdf_path)


# ─────────────────────────────── info ───────────────────────────────

@app.command()
def info(paper_id: str) -> None:
    """Show full details for one paper."""
    config = load_config()
    conn = connect(config.db_path)
    row = get_paper(conn, paper_id)
    if not row:
        console.print(f"[red]Not found:[/red] {paper_id}")
        raise typer.Exit(1)
    console.print(f"[bold]{row['title']}[/bold]")
    console.print(f"[dim]id=[/dim]{row['paper_id']}  [dim]topic=[/dim][cyan]{row['topic']}[/cyan]  [dim]arxiv=[/dim]{row['arxiv_id'] or '-'}")
    console.print(f"[dim]authors=[/dim]{', '.join(json.loads(row['authors']))}")
    console.print(f"[dim]file=[/dim]{row['pdf_path']}")
    console.print(f"[dim]added=[/dim]{row['added_at']}")
    console.print("")
    if row["summary"]:
        console.print("[bold]Summary[/bold]")
        console.print(row["summary"])
        console.print("")
    if row["abstract"]:
        console.print("[bold]Abstract[/bold]")
        console.print(row["abstract"])
    if row["notes"]:
        console.print("\n[bold]Notes[/bold]")
        console.print(row["notes"])


# ─────────────────────────────── note ───────────────────────────────

@app.command()
def note(
    paper_id: str,
    text: Annotated[str | None, typer.Option("--text", help="Inline note text")] = None,
    append: Annotated[bool, typer.Option("--append", "-a", help="Append instead of replace")] = False,
    edit: Annotated[bool, typer.Option("--edit", "-e", help="Open in $EDITOR")] = False,
    heading: Annotated[str | None, typer.Option("--heading", help="Section heading when appending")] = None,
    from_file: Annotated[Path | None, typer.Option("--file", help="Read note body from a file")] = None,
) -> None:
    """Add or edit notes on a paper."""
    import os

    config = load_config()
    conn = connect(config.db_path)
    if not get_paper(conn, paper_id):
        console.print(f"[red]Not found:[/red] {paper_id}")
        raise typer.Exit(1)

    if edit:
        editor = os.environ.get("EDITOR", "vim")
        target = notes_mod.note_path(config, paper_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.call([editor, str(target)])
        body = target.read_text() if target.exists() else ""
        notes_mod.write_note(conn, config, paper_id, body)
        console.print(f"[green]Saved note:[/green] {target}")
        return

    body = text or (from_file.read_text() if from_file else None)
    if body is None:
        console.print("[red]Nothing to write.[/red] Provide --text, --file, or --edit.")
        raise typer.Exit(2)

    if append:
        notes_mod.append_note(conn, config, paper_id, body, heading=heading)
    else:
        notes_mod.write_note(conn, config, paper_id, body)
    console.print("[green]Note saved.[/green]")


# ─────────────────────────────── retag ──────────────────────────────

@app.command()
def retag(
    paper_id: str,
    new_topic: Annotated[str | None, typer.Option("--to", help="New topic name")] = None,
) -> None:
    """Move a paper to a different topic folder."""
    config = load_config()
    conn = connect(config.db_path)
    row = get_paper(conn, paper_id)
    if not row:
        console.print(f"[red]Not found:[/red] {paper_id}")
        raise typer.Exit(1)

    if not new_topic:
        suggestions = suggest_topics(
            conn=conn, config=config,
            title=row["title"], abstract=row["abstract"], summary=row["summary"],
        )
        new_topic = _interactive_pick(suggestions, config=config)

    if not config.get_topic(new_topic):
        config.add_topic(Topic(name=new_topic))

    old_path = Path(config.root) / row["pdf_path"]
    new_dir = config.papers_dir / new_topic
    new_dir.mkdir(parents=True, exist_ok=True)
    new_path = new_dir / old_path.name
    if old_path.exists() and old_path != new_path:
        shutil.move(str(old_path), str(new_path))
    update_topic(conn, paper_id, new_topic, str(new_path.relative_to(config.root)))
    console.print(f"[green]Moved[/green] {paper_id} → [cyan]{new_topic}[/cyan]")


# ─────────────────────────────── topics ─────────────────────────────

@app.command()
def topics() -> None:
    """List configured topics and paper counts."""
    config = load_config()
    conn = connect(config.db_path)
    rows = conn.execute("SELECT topic, COUNT(*) AS n FROM papers GROUP BY topic").fetchall()
    counts = {r["topic"]: r["n"] for r in rows}
    table = Table(title="Topics")
    table.add_column("Name", style="cyan")
    table.add_column("Papers", justify="right")
    table.add_column("Description", style="dim")
    for t in config.topics:
        table.add_row(t.name, str(counts.get(t.name, 0)), t.description)
    extras = set(counts) - {t.name for t in config.topics}
    for extra in extras:
        table.add_row(f"[yellow]{extra}[/yellow]", str(counts[extra]), "(unregistered)")
    console.print(table)


# ─────────────────────────────── retro ──────────────────────────────

@app.command()
def retro(
    sources: Annotated[list[Path] | None, typer.Argument(help="Directories to scan")] = None,
    move: Annotated[bool, typer.Option("--move", help="Move files instead of copying")] = False,
    auto_topic: Annotated[bool, typer.Option("--auto-topic", help="Pick top topic suggestion without asking")] = True,
    limit: Annotated[int | None, typer.Option("--limit", help="Max papers to process")] = None,
    no_summary: Annotated[bool, typer.Option("--no-summary")] = False,
) -> None:
    """Batch-import PDFs from existing folders (e.g. ~/Documents/Papers, iCloud)."""
    from .retro import retro_ingest

    config = load_config()
    if not sources:
        sources = [
            Path.home() / "Documents" / "Papers",
            Path.home() / "Library/Mobile Documents/iCloud~com~pspdfkit~viewer/Documents",
        ]
    retro_ingest(
        config=config,
        sources=sources,
        move=move,
        auto_topic=auto_topic,
        limit=limit,
        skip_summary=no_summary,
        console=console,
    )


# ─────────────────────────────── enrich ────────────────────────────

@app.command()
def enrich() -> None:
    """Backfill missing metadata on already-ingested papers (published date, etc.)."""
    from .enrich import enrich_all

    config = load_config()
    enrich_all(config, console=console)


# ─────────────────────────────── reclassify ─────────────────────────

@app.command()
def reclassify(
    only_topic: Annotated[str | None, typer.Option("--from", help="Only touch papers currently in this topic")] = None,
    apply: Annotated[bool, typer.Option("--apply", help="Actually move files + update DB (default is dry-run)")] = False,
) -> None:
    """Bulk re-run topic classification, using description-seed centroids.

    Use this after a bad retro ingest, or after tuning topics / thresholds.
    By default shows what would change without touching anything.
    """
    from .reclassify import reclassify_all

    config = load_config()
    reclassify_all(config, dry_run=not apply, only_topic=only_topic, console=console)


# ─────────────────────────────── reindex ────────────────────────────

@app.command()
def reindex() -> None:
    """Rebuild the SQLite index from meta/*.json (use after manual file moves)."""
    from .reindex import rebuild_index

    config = load_config()
    rebuild_index(config, console=console)


# ─────────────────────────────── server ─────────────────────────────

@app.command()
def serve(
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port")] = None,
) -> None:
    """Run the local web UI (foreground). For daemon mode, use the knowledge-ctl script."""
    import uvicorn

    from .server import build_app

    config = load_config()
    uvicorn.run(
        build_app(config),
        host=host or config.server_host,
        port=port or config.server_port,
        log_level="info",
    )


# ─────────────────────────────── helpers ────────────────────────────

def _render_paper_header(ctx: dict) -> None:
    """Show title / authors / date / abstract before the topic picker."""
    if not ctx:
        return
    title = ctx.get("title", "")
    authors = ctx.get("authors") or []
    abstract = ctx.get("abstract", "")
    published = ctx.get("published", "")
    summary = ctx.get("summary", "")
    console.print("")
    console.rule("[bold]Paper[/bold]")
    if title:
        console.print(f"[bold]{title}[/bold]")
    if authors:
        shown = ", ".join(authors[:3]) + (", …" if len(authors) > 3 else "")
        console.print(f"[dim]authors:[/dim] {shown}")
    if published:
        console.print(f"[dim]date:[/dim] {published}")
    if summary:
        console.print(f"\n[bold]Summary[/bold]\n{summary}\n")
    elif abstract:
        snippet = abstract[:600]
        if len(abstract) > 600:
            snippet += "…"
        console.print(f"\n[bold]Abstract[/bold]\n{snippet}\n")
    console.rule()


def _interactive_pick(suggestions: list[TopicSuggestion], *, config) -> str:
    if not suggestions:
        console.print("[yellow]No topic suggestions; defaulting to 'uncategorized'.[/yellow]")
        return "uncategorized"

    table = Table(title="Topic suggestions")
    table.add_column("#", style="dim", width=3)
    table.add_column("Topic", style="cyan")
    table.add_column("Score", justify="right")
    table.add_column("Kind")
    table.add_column("Why", style="dim")
    for i, s in enumerate(suggestions, start=1):
        kind = "[yellow]NEW[/yellow]" if s.is_new else "existing"
        table.add_row(str(i), s.topic, f"{s.score:.2f}" if not s.is_new else "—", kind, s.reason)
    console.print(table)

    console.print(
        "[dim]Pick a number (Enter = #1), or type a new topic name directly "
        "(lowercase, hyphen-separated).[/dim]"
    )
    raw = Prompt.ask("Choice", default="1").strip()
    if not raw:
        return suggestions[0].topic
    # If it parses as an int, treat as index. Otherwise it's a free-form topic name.
    try:
        choice = int(raw)
        idx = max(1, min(choice, len(suggestions))) - 1
        return suggestions[idx].topic
    except ValueError:
        # User typed a topic name. Normalise: lowercase, spaces→hyphens.
        custom = re.sub(r"[^a-z0-9\-]+", "-", raw.lower()).strip("-")
        return custom or suggestions[0].topic


def _print_paper_card(paper, root: Path) -> None:
    console.print(f"\n[green]✓ Indexed:[/green] [bold]{paper.title}[/bold]")
    console.print(f"  [dim]id=[/dim]{paper.paper_id}   [dim]topic=[/dim][cyan]{paper.topic}[/cyan]")
    console.print(f"  [dim]file=[/dim]{root / paper.pdf_path}")
    if paper.summary:
        console.print(f"\n  [bold]Summary:[/bold] {paper.summary}\n")
    elif paper.abstract:
        console.print(f"\n  [bold]Abstract:[/bold] {paper.abstract[:400]}…\n")


def _open_file(path: Path) -> None:
    if path.exists():
        subprocess.call(["open", str(path)])


if __name__ == "__main__":
    app()
