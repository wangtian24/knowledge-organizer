"""FastAPI web server — search UI + notes editor."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import notes as notes_mod
from . import search as search_mod
from .config import Config, load_config
from .embed import embed_one
from .index import all_papers, connect, get_paper

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
TEMPLATES = Jinja2Templates(directory=str(REPO_ROOT / "templates"))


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
        topics = sorted({r["topic"] for r in rows})
        return TEMPLATES.TemplateResponse(
            "index.html",
            {
                "request": request,
                "count": len(rows),
                "topics": topics,
                "all_topics": [t.name for t in config.topics],
            },
        )

    @app.get("/api/search", response_class=HTMLResponse)
    def search(
        request: Request,
        q: str = "",
        topic: str | None = None,
        mode: str = "hybrid",
        limit: int = 30,
    ):
        conn = connect(config.db_path)
        if not q.strip():
            hits = search_mod.list_all(conn, topic=topic or None, limit=limit)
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
                topic=topic or None,
                mode=actual_mode,
                limit=limit,
            )
        return TEMPLATES.TemplateResponse(
            "_results.html",
            {"request": request, "hits": hits, "q": q},
        )

    @app.get("/api/paper/{paper_id}")
    def paper_info(paper_id: str):
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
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
        }

    @app.get("/paper/{paper_id}", response_class=HTMLResponse)
    def paper_page(request: Request, paper_id: str):
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        return TEMPLATES.TemplateResponse(
            "paper.html",
            {
                "request": request,
                "paper": {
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
                },
            },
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
        conn = connect(config.db_path)
        row = get_paper(conn, paper_id)
        if not row:
            raise HTTPException(404)
        path = config.root / row["pdf_path"]
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(str(path), media_type="application/pdf", filename=path.name)

    return app
