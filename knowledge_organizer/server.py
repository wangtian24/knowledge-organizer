"""FastAPI web server — search UI + notes editor."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import notes as notes_mod
from . import search as search_mod
from .config import Config, load_config
from .embed import embed_one
from .index import all_papers, connect, count_papers, get_paper

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
TEMPLATES = Jinja2Templates(directory=str(REPO_ROOT / "templates"))
PAGE_SIZE = 50


def humanize_ago(iso_str: str) -> str:
    """Return "3d ago", "2mo ago", etc. for an ISO timestamp."""
    if not iso_str:
        return ""
    try:
        t = datetime.fromisoformat(iso_str)
    except ValueError:
        return iso_str
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - t
    s = int(delta.total_seconds())
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{s // 60}m ago"
    if s < 86400:
        return f"{s // 3600}h ago"
    d = s // 86400
    if d < 30:
        return f"{d}d ago"
    if d < 365:
        return f"{d // 30}mo ago"
    return f"{d // 365}y ago"


def humanize_published(s: str) -> str:
    """Normalise a paper date to "16 Apr 2026", from ISO or "DD MMM YYYY"."""
    if not s:
        return ""
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d", "%d %b %Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%d %b %Y")
        except ValueError:
            continue
    # iso w/ fractional seconds etc
    try:
        return datetime.fromisoformat(s).strftime("%d %b %Y")
    except ValueError:
        return s


TEMPLATES.env.filters["ago"] = humanize_ago
TEMPLATES.env.filters["paper_date"] = humanize_published


def build_app(config: Config | None = None) -> FastAPI:
    config = config or load_config()
    app = FastAPI(title="knowledge-organizer")

    static_dir = REPO_ROOT / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        conn = connect(config.db_path)
        rows = all_papers(conn)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["topic"]] = counts.get(r["topic"], 0) + 1
        ordered: list[tuple[str, int]] = []
        seen: set[str] = set()
        for t in config.topics:
            n = counts.get(t.name, 0)
            if n > 0:
                ordered.append((t.name, n))
                seen.add(t.name)
        for name, n in sorted(counts.items()):
            if name not in seen:
                ordered.append((name, n))
        return TEMPLATES.TemplateResponse(
            "index.html",
            {"request": request, "count": len(rows), "topic_counts": ordered},
        )

    @app.get("/api/search", response_class=HTMLResponse)
    def search(
        request: Request,
        q: str = "",
        topic: str | None = None,
        mode: str = "hybrid",
        page: int = 1,
        limit: int = 30,
    ):
        conn = connect(config.db_path)
        pagination = None
        topic = topic or None

        if not q.strip():
            page = max(1, page)
            offset = (page - 1) * PAGE_SIZE
            total = count_papers(conn, topic)
            hits = search_mod.list_all(conn, topic=topic, limit=PAGE_SIZE, offset=offset)
            total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
            pagination = {
                "page": page,
                "pages": total_pages,
                "total": total,
                "per_page": PAGE_SIZE,
                "has_prev": page > 1,
                "has_next": page < total_pages,
                "topic": topic or "",
            }
        else:
            q_emb = None
            actual_mode = mode
            if mode in ("hybrid", "vector"):
                try:
                    q_emb = embed_one(
                        q, model_name=config.embed_model, cache_dir=config.models_cache_dir
                    )
                except Exception:
                    actual_mode = "keyword"
            hits = search_mod.hybrid_search(
                conn, q,
                query_embedding=q_emb,
                topic=topic,
                mode=actual_mode,
                limit=limit,
            )

        return TEMPLATES.TemplateResponse(
            "_results.html",
            {"request": request, "hits": hits, "q": q, "pagination": pagination},
        )

    @app.get("/api/paper/{paper_id}")
    def paper_info(paper_id: str):
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        return _row_to_dict(row)

    @app.get("/paper/{paper_id}", response_class=HTMLResponse)
    def paper_page(request: Request, paper_id: str):
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        return TEMPLATES.TemplateResponse(
            "paper.html", {"request": request, "paper": _row_to_dict(row)}
        )

    @app.post("/api/paper/{paper_id}/notes")
    def save_notes(paper_id: str, body: str = Form(...)):
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        notes_mod.write_note(conn, config, paper_id, body)
        return JSONResponse({"ok": True})

    @app.get("/pdf/{paper_id}")
    def pdf(paper_id: str):
        """Serve the PDF inline so the browser displays it instead of downloading."""
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        path = config.root / row["pdf_path"]
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(
            str(path),
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{path.name}"'},
        )

    @app.get("/api/open/{paper_id}")
    def open_in_default(paper_id: str):
        """Tell the OS to open the local PDF in its default app (Preview on macOS)."""
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        path = config.root / row["pdf_path"]
        if not path.exists():
            raise HTTPException(404)
        cmd = _platform_open_cmd(path)
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            raise HTTPException(500, f"open failed: {e}") from e
        return Response(status_code=204)

    return app


def _row_to_dict(row) -> dict:
    keys = set(row.keys())
    return {
        "paper_id": row["paper_id"],
        "title": row["title"],
        "authors": json.loads(row["authors"]),
        "abstract": row["abstract"],
        "summary": row["summary"],
        "topic": row["topic"],
        "source": row["source"],
        "pdf_path": row["pdf_path"],
        "notes": row["notes"],
        "added_at": row["added_at"],
        "arxiv_id": row["arxiv_id"],
        "published": row["published"] if "published" in keys else "",
    }


def _platform_open_cmd(path: Path) -> list[str]:
    if sys.platform == "darwin":
        return ["open", str(path)]
    if sys.platform.startswith("linux"):
        return ["xdg-open", str(path)]
    if sys.platform.startswith("win"):
        return ["cmd", "/c", "start", "", str(path)]
    return ["open", str(path)]
