"""End-to-end ingest pipeline: download → extract → summarize → topic → index."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from .config import Config, Topic
from .embed import embed_one
from .extract import extract_first_pages, extract_text, guess_abstract, guess_arxiv_id, guess_title
from .fetch import content_hash_id, download_pdf, fetch_arxiv_metadata, resolve_input, safe_slug
from .index import connect, get_paper, upsert_paper
from .models import Paper
from .summarize import generate_summary
from .topics import TopicSuggestion, suggest_topics


def ingest_from_url_or_id(
    *,
    config: Config,
    user_input: str,
    topic_chooser=None,
    skip_summary: bool = False,
) -> Paper:
    """Download and index a paper identified by arxiv id, arxiv url, or pdf url.

    `topic_chooser` takes a list of `TopicSuggestion` and returns the chosen topic name.
    If None, picks the highest-scoring suggestion (or 'uncategorized' if nothing above threshold).
    """
    resolved = resolve_input(user_input)
    meta = fetch_arxiv_metadata(resolved.arxiv_id) if resolved.arxiv_id else {}

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        download_pdf(resolved.pdf_url, tmp_path)
        return ingest_from_path(
            config=config,
            pdf_path=tmp_path,
            arxiv_id=resolved.arxiv_id,
            pdf_url=resolved.pdf_url,
            source=resolved.source,
            known_metadata=meta,
            topic_chooser=topic_chooser,
            skip_summary=skip_summary,
            move=True,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def ingest_from_path(
    *,
    config: Config,
    pdf_path: Path,
    arxiv_id: str | None = None,
    pdf_url: str = "",
    source: str = "",
    known_metadata: dict | None = None,
    topic_chooser=None,
    skip_summary: bool = False,
    move: bool = False,
) -> Paper:
    """Index an existing local PDF."""
    known_metadata = known_metadata or {}
    first_pages = extract_first_pages(pdf_path, n=2)

    # Figure out arxiv id if unknown
    if not arxiv_id:
        arxiv_id = guess_arxiv_id(first_pages, filename=pdf_path.name)
        if arxiv_id and not known_metadata:
            try:
                known_metadata = fetch_arxiv_metadata(arxiv_id)
            except Exception:
                known_metadata = {}

    title = known_metadata.get("title") or guess_title(first_pages)
    authors = known_metadata.get("authors") or []
    abstract = known_metadata.get("abstract") or guess_abstract(first_pages)

    paper_id = arxiv_id or content_hash_id(pdf_path)

    # If we already have it indexed, short-circuit
    conn = connect(config.db_path)
    existing = get_paper(conn, paper_id)
    if existing:
        conn.close()
        return Paper.from_dict(_row_to_paper_dict(existing))

    # Full text + summary
    fulltext = extract_text(pdf_path)
    summary = ""
    if not skip_summary:
        summary = generate_summary(
            title=title,
            abstract=abstract,
            fulltext=fulltext,
            model=config.summary_model,
        )

    # Topic suggestion
    suggestions = suggest_topics(
        conn=conn, config=config, title=title, abstract=abstract, summary=summary
    )
    topic_name = _pick_topic(suggestions, config, topic_chooser)
    if topic_name and not config.get_topic(topic_name):
        desc = next((s.description for s in suggestions if s.topic == topic_name), "")
        config.add_topic(Topic(name=topic_name, description=desc))

    # Final file location
    slug = safe_slug(title)
    filename = f"{slug} - {paper_id}.pdf"
    dest_dir = config.papers_dir / topic_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists():
        # Collision: fallback name
        dest = dest_dir / f"{slug} - {paper_id} - {pdf_path.stat().st_size}.pdf"
    if move:
        shutil.move(str(pdf_path), str(dest))
    else:
        shutil.copy2(str(pdf_path), str(dest))

    # Embedding for vector search
    embed_text = " ".join(filter(None, [title, summary or abstract]))[:4000]
    try:
        embedding = embed_one(embed_text, model_name=config.embed_model, cache_dir=config.models_cache_dir)
    except Exception:
        embedding = None

    rel_pdf = str(dest.relative_to(config.root))
    paper = Paper(
        paper_id=paper_id,
        title=title,
        authors=authors,
        abstract=abstract,
        summary=summary,
        topic=topic_name,
        source=source or pdf_url,
        arxiv_id=arxiv_id,
        pdf_path=rel_pdf,
        fulltext_chars=len(fulltext),
    )

    upsert_paper(conn, paper, fulltext=fulltext, embedding=embedding)

    # Also write the metadata sidecar JSON (source of truth — we can rebuild index from these)
    meta_path = config.meta_dir / f"{paper_id}.json"
    meta_path.write_text(paper.to_json())

    conn.close()
    return paper


def _pick_topic(suggestions: list[TopicSuggestion], config: Config, topic_chooser) -> str:
    if topic_chooser is not None:
        return topic_chooser(suggestions)
    if not suggestions:
        return "uncategorized"
    best = suggestions[0]
    if not best.is_new and best.score >= config.topic_sim_medium:
        return best.topic
    return "uncategorized"


def _row_to_paper_dict(row) -> dict:
    import json as _json

    return {
        "paper_id": row["paper_id"],
        "title": row["title"],
        "authors": _json.loads(row["authors"]),
        "abstract": row["abstract"],
        "summary": row["summary"],
        "topic": row["topic"],
        "source": row["source"],
        "arxiv_id": row["arxiv_id"],
        "added_at": row["added_at"],
        "pdf_path": row["pdf_path"],
        "fulltext_chars": len(row["fulltext"]) if row["fulltext"] else 0,
        "tags": _json.loads(row["tags"]),
    }
