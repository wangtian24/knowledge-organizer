"""Backfill metadata that was missing on first ingest (e.g. `published` date).

Strategy:
1. Batch-fetch the arxiv API (up to 100 ids per call). Sleep between batches.
2. For each paper still missing a date, fall back to the PDF spine regex.
3. Both the SQLite row and the meta sidecar JSON are updated.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable

import httpx

from .config import Config
from .extract import extract_first_pages, guess_published_date
from .fetch import fetch_arxiv_metadata_batch
from .index import all_papers, connect
from .models import Paper

BATCH_SIZE = 50          # arxiv API accepts comma-joined ids; stay conservative
BATCH_SLEEP_SEC = 3.0    # arxiv asks for 3 seconds between requests
RETRY_SLEEP_SEC = 20.0   # on HTTP 429, back off this long before retrying the batch
MAX_RETRIES = 2


def _chunks(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


def _fetch_batch_with_retry(ids: list[str], *, console=None) -> dict[str, dict]:
    """Run one arxiv batch call, retrying on 429 with backoff."""
    attempt = 0
    while True:
        try:
            return fetch_arxiv_metadata_batch(ids)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < MAX_RETRIES:
                attempt += 1
                wait = RETRY_SLEEP_SEC * attempt
                if console:
                    console.print(f"  [yellow]429 rate-limited; backing off {wait:.0f}s (attempt {attempt})[/yellow]")
                time.sleep(wait)
                continue
            if console:
                console.print(f"  [red]arxiv api batch failed:[/red] {e}")
            return {}
        except Exception as e:
            if console:
                console.print(f"  [red]arxiv api batch error:[/red] {e}")
            return {}


def enrich_all(config: Config, *, console=None) -> int:
    """Fill missing `published` dates. Returns number of papers updated."""
    conn = connect(config.db_path)
    rows = all_papers(conn)
    needy = [r for r in rows if not r["published"]]
    if not needy:
        if console:
            console.print("[green]Nothing to enrich — every paper already has a date.[/green]")
        return 0

    # 1. Batch-fetch all the arxiv-id papers
    with_id = [r for r in needy if r["arxiv_id"]]
    without_id = [r for r in needy if not r["arxiv_id"]]
    if console:
        console.print(
            f"Enriching {len(needy)} papers "
            f"({len(with_id)} with arxiv id, {len(without_id)} without)"
        )

    api_results: dict[str, dict] = {}
    batches = list(_chunks([r["arxiv_id"] for r in with_id], BATCH_SIZE))
    for i, batch in enumerate(batches, start=1):
        if console:
            console.print(f"  [dim]arxiv batch {i}/{len(batches)} ({len(batch)} ids)[/dim]")
        got = _fetch_batch_with_retry(batch, console=console)
        api_results.update(got)
        if i < len(batches):
            time.sleep(BATCH_SLEEP_SEC)

    # 2. Apply results + PDF fallback for any still-missing papers
    n_updated = 0
    for r in needy:
        published = ""
        if r["arxiv_id"] and r["arxiv_id"] in api_results:
            published = (api_results[r["arxiv_id"]].get("published") or "")[:25]
            source = "arxiv"
        if not published:
            pdf = config.root / r["pdf_path"]
            if pdf.exists():
                try:
                    published = guess_published_date(extract_first_pages(pdf, n=1))
                    source = "pdf-spine"
                except Exception:
                    published = ""
        if published:
            _update_published(conn, config, r, published)
            n_updated += 1
            if console:
                console.print(
                    f"  [green]+[/green] {r['paper_id']:>15}  [cyan]{published:<25}[/cyan]"
                    f"  [dim]({source})[/dim]  {r['title'][:55]}"
                )

    conn.close()
    if console:
        console.print(
            f"\n[green]Enrich done:[/green] {n_updated}/{len(needy)} updated "
            f"({len(needy) - n_updated} still missing)"
        )
    return n_updated


def _update_published(
    conn: sqlite3.Connection, config: Config, row: sqlite3.Row, published: str
) -> None:
    conn.execute(
        "UPDATE papers SET published = ? WHERE paper_id = ?",
        (published, row["paper_id"]),
    )
    conn.commit()
    meta_path = config.meta_dir / f"{row['paper_id']}.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text())
        data["published"] = published
        meta_path.write_text(Paper.from_dict(data).to_json())
