# knowledge-organizer

A personal paper + knowledge management system. Download research papers with one command, auto-organize into topic folders, search by keyword **and** semantics, keep notes that are indexed alongside abstracts and summaries, and serve it all from a local web UI.

Designed to be small, transparent, and tweakable — everything is plain files (PDFs, markdown notes, JSON metadata) plus a single SQLite database. No cloud dependencies.

## What it does

- **Download by arxiv ID / URL / PDF URL** → auto-extracts title, authors, abstract, generates an LLM summary
- **Conservative topic placement** — offers your existing topics first (ranked by semantic similarity), only proposes a new topic when the paper doesn't fit anywhere
- **Hybrid search** — BM25 keyword search (SQLite FTS5) + vector search (sqlite-vec + local sentence-transformers), fused with reciprocal-rank fusion. Every hit shows *why* it matched.
- **Notes** — markdown per paper, indexed in the same FTS + vector index, searchable with `find-paper`
- **Web UI daemon** — single-page HTMX app at `http://127.0.0.1:8765`, backed by FastAPI, managed via launchd
- **Retro ingest** — scan existing folders (`~/Documents/Papers`, iCloud PSPDFKit) and backfill the library, including force-downloading iCloud placeholders

## Install

Requires Python 3.12, Poetry, and macOS (launchd is used for the daemon; everything else works cross-platform).

```bash
git clone https://github.com/<you>/knowledge-organizer ~/workspace/knowledge-organizer
cd ~/workspace/knowledge-organizer
./install.sh
```

This creates:

- `~/knowledge/` — all your data (papers, notes, index, config)
- `~/scripts/{get-paper,find-paper,knowledge-ctl}` — convenience CLIs
- A Poetry-managed virtualenv at `./.venv`

Add `~/scripts` to your PATH if it isn't already.

Set your Anthropic key for LLM summaries and smart topic names (optional — works without):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Use

### Download a paper

```bash
get-paper 2604.15034
get-paper https://arxiv.org/abs/2401.00001
get-paper https://some-conference.org/papers/foo.pdf
```

Interactive topic picker runs by default. Skip it:

```bash
get-paper 2604.15034 --topic llm-agents     # force a topic
get-paper 2604.15034 --auto                  # take top suggestion
```

### Search

```bash
find-paper "self-evolving agents"
find-paper "routing" --topic routing --mode keyword
find-paper "agents that plan long horizons" --mode vector
find-paper --topic llm-agents                 # no query → browse by topic
find-paper "autogenesis" --open               # open top hit in Preview
```

Each result shows match attribution: keyword rank, vector cosine, and which fields (title/abstract/summary/notes) hit.

### Notes

```bash
knowledge note 2604.15034 --edit                      # open in $EDITOR
knowledge note 2604.15034 --text "A specific insight" --append
knowledge note 2604.15034 --file session-transcript.md --append --heading "Discussion with Claude"
```

Notes are indexed immediately. Search them with `find-paper "..."` — matches show `fields=notes` in the "why" column.

### Retag / reorganize

```bash
knowledge retag 2604.15034                     # interactive suggestion picker
knowledge retag 2604.15034 --to alignment      # forced
knowledge topics                               # list topics + paper counts
```

### Retro-import existing papers

```bash
knowledge retro                                # scans ~/Documents/Papers + iCloud pspdfkit
knowledge retro ~/Downloads/papers --move      # custom source, move instead of copy
knowledge retro --limit 20 --no-summary        # quick backfill without LLM calls
```

iCloud `.icloud` placeholders get `brctl download`'d automatically (with a short wait).

### Web UI daemon

```bash
knowledge-ctl start         # install launchd plist + start
knowledge-ctl status
knowledge-ctl logs
knowledge-ctl restart
knowledge-ctl stop
knowledge-ctl reindex       # rebuild SQLite from meta/*.json (safe)
knowledge-ctl uninstall
```

Then open `http://127.0.0.1:8765`.

## Design

### Data layout

```
~/knowledge/
├── papers/               # PDFs, organized by topic subfolder
│   ├── llm-agents/
│   ├── routing/
│   └── uncategorized/
├── meta/<paper_id>.json  # authoritative metadata sidecar
├── notes/<paper_id>.md   # your freeform markdown notes
├── index/knowledge.db    # SQLite (FTS5 + sqlite-vec), derivable from meta + notes + pdfs
├── models/               # cached sentence-transformers weights
├── logs/                 # daemon logs
└── config.yml            # topics, thresholds, model choices
```

The SQLite index is a **cache**. You can delete it and run `knowledge reindex` to rebuild from meta+notes+PDFs. This keeps the system resilient — your data lives in plain files.

### Search

- **Keyword:** FTS5 with porter stemming. BM25 scoring.
- **Vector:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local, ~80MB). Stored in `sqlite-vec` inside the same DB.
- **Fusion:** reciprocal-rank fusion (`k=60`) across keyword + vector rankings. Each `Hit` retains `keyword_rank`, `vector_rank`, `vector_score`, and `matched_fields` so the UI can show *why* a result showed up.

Switch modes with `--mode keyword|vector|hybrid`.

### Conservative topic suggestion

When you ingest a paper:

1. Embed title + summary (or abstract if no summary).
2. For each existing topic, compute the **centroid** of its papers' embeddings. For topics with zero papers (bootstrapping), use an embedding of the topic's description as the seed.
3. Rank topics by cosine similarity.
4. Show top-N existing topics. Only propose a **new** topic if the best existing similarity is below `topic_sim_high` (default `0.55`).
5. If the best existing is above `topic_sim_medium` (default `0.35`), pressing Enter accepts it — the common path.

Adjust thresholds in `~/knowledge/config.yml`.

### LLM summaries

On each download, if `ANTHROPIC_API_KEY` is set, we generate an 80–150 word summary with Claude Haiku 4.5. The summary is written into the index and shown as the card body in search results. If no API key, we fall back to the abstract. Nothing breaks without the key.

## Slash commands for Claude Code

Drop thin wrappers into `~/.claude/commands/`:

```markdown
<!-- ~/.claude/commands/get-paper.md -->
Run `~/scripts/get-paper $ARGUMENTS`. Report the result.
```

```markdown
<!-- ~/.claude/commands/find-paper.md -->
Run `~/scripts/find-paper $ARGUMENTS`. Format the results as a numbered list.
```

Then `/get-paper 2604.15034` and `/find-paper query` work inside any Claude Code session. An MCP-tool integration (so Claude can call `add_note` itself during a discussion) is on the roadmap.

## Notes on notes (the stretch feature)

Three escalating levels:

1. **Manual** — `knowledge note <id> --edit` or `--text "..." --append`. Works today.
2. **Session capture** — at the end of a Claude Code conversation about a paper, run `knowledge note <id> --file transcript.md --append --heading "Session YYYY-MM-DD"`. Easy to automate with a tiny shell alias once you know the paper_id.
3. **Agent-native (todo)** — expose `add_note(paper_id, text)` as an MCP tool so Claude can capture its own insights during a discussion without you thinking about it. The repo is structured to make adding this a small change — drop a new file in `knowledge_organizer/mcp_server.py`.

## Development

```bash
poetry run pytest
poetry run ruff check .
poetry run mypy knowledge_organizer
```

Layout:

- `knowledge_organizer/config.py` — paths, topics, thresholds
- `knowledge_organizer/fetch.py` — arxiv/URL resolver + PDF download
- `knowledge_organizer/extract.py` — `pymupdf` wrappers + metadata sniffing
- `knowledge_organizer/summarize.py` — Anthropic client
- `knowledge_organizer/embed.py` — sentence-transformers wrapper
- `knowledge_organizer/index.py` — SQLite schema + CRUD
- `knowledge_organizer/search.py` — keyword / vector / hybrid
- `knowledge_organizer/topics.py` — conservative topic suggestion
- `knowledge_organizer/ingest.py` — end-to-end download→index pipeline
- `knowledge_organizer/retro.py` — batch import (handles iCloud placeholders)
- `knowledge_organizer/notes.py` — notes CRUD
- `knowledge_organizer/reindex.py` — rebuild SQLite from meta sidecars
- `knowledge_organizer/server.py` — FastAPI app
- `knowledge_organizer/cli.py` — typer entry point

## Roadmap

- [ ] MCP tool (`add_note`, `find_paper`, `paper_info`) so Claude can interact with the library from any agent session
- [ ] BibTeX / Zotero export
- [ ] Per-paper citation graph (pull references via Semantic Scholar API)
- [ ] Cross-paper note: "papers I've noted about X"
- [ ] Better chunked embeddings for long-paper semantic search (currently one vector per paper)

## License

MIT.
