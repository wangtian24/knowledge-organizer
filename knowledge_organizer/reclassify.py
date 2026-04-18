"""Bulk re-classify papers, typically after topic thresholds or seeds change.

Strategy: compute centroids from **description seeds only** (so the bootstrap
problem — one bad initial assignment biasing everyone else — goes away). Then
re-score every paper and move it if the new best topic clears the medium threshold.
Otherwise, send it to ``uncategorized``.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import numpy as np

from .config import Config
from .embed import embed_one
from .index import all_papers, connect, update_topic
from .models import Paper
from .topics import _safe_embed_batch


def _seed_only_centroids(config: Config) -> dict[str, np.ndarray]:
    """Build centroids from topic descriptions only — ignores current paper placements."""
    seeds = [f"{t.name}: {t.description}" if t.description else t.name for t in config.topics]
    vecs = _safe_embed_batch(seeds, config=config)
    return {t.name: v for t, v in zip(config.topics, vecs, strict=False)}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def reclassify_all(
    config: Config,
    *,
    dry_run: bool = True,
    only_topic: str | None = None,
    console=None,
) -> list[tuple[str, str, str, float]]:
    """Re-classify every paper (or only those currently in `only_topic`).

    Returns a list of `(paper_id, old_topic, new_topic, best_score)` tuples.
    If `dry_run`, no filesystem or DB changes are made.
    """
    conn = connect(config.db_path)
    centroids = _seed_only_centroids(config)
    rows = all_papers(conn)

    changes: list[tuple[str, str, str, float]] = []
    for row in rows:
        if only_topic and row["topic"] != only_topic:
            continue
        text = " ".join(
            filter(None, [row["title"], row["summary"] or row["abstract"]])
        )[:4000]
        try:
            q = embed_one(text, model_name=config.embed_model, cache_dir=config.models_cache_dir)
        except Exception:
            continue

        scored = sorted(
            ((name, _cosine(q, c)) for name, c in centroids.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        best_name, best_score = scored[0]
        new_topic = best_name if best_score >= config.topic_sim_medium else "uncategorized"
        changes.append((row["paper_id"], row["topic"], new_topic, best_score))

        if console:
            marker = "→" if new_topic != row["topic"] else " "
            console.print(
                f"  {marker} {row['paper_id']:>14}  {row['topic']:<16} → {new_topic:<16}  ({best_score:.2f})  {row['title'][:55]}"
            )

        if not dry_run and new_topic != row["topic"]:
            _move_paper(conn, config, row, new_topic)

    if console:
        moved = sum(1 for c in changes if c[1] != c[2])
        console.print(
            f"\n[green]Reclassify {'(dry-run) ' if dry_run else ''}done:[/green] "
            f"{moved} / {len(changes)} would change topic"
        )
    return changes


def _move_paper(conn: sqlite3.Connection, config: Config, row: sqlite3.Row, new_topic: str) -> None:
    """Move the PDF + update meta JSON + update DB."""
    import json

    old_path = config.root / row["pdf_path"]
    new_dir = config.papers_dir / new_topic
    new_dir.mkdir(parents=True, exist_ok=True)
    new_path = new_dir / old_path.name
    if old_path.exists() and old_path != new_path:
        if new_path.exists():
            # Extremely unlikely filename collision — leave the file, just update metadata
            new_path = new_dir / (old_path.stem + "-dup" + old_path.suffix)
        shutil.move(str(old_path), str(new_path))

    rel = str(new_path.relative_to(config.root))
    update_topic(conn, row["paper_id"], new_topic, rel)

    # Keep the meta sidecar in sync so `reindex` stays consistent.
    meta_path = config.meta_dir / f"{row['paper_id']}.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text())
        data["topic"] = new_topic
        data["pdf_path"] = rel
        meta_path.write_text(Paper.from_dict(data).to_json())
