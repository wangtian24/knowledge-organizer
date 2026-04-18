"""Paths, config loading, topic registry."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_ROOT = Path(os.environ.get("KNOWLEDGE_ROOT", str(Path.home() / "knowledge")))


@dataclass
class Topic:
    name: str
    description: str = ""


@dataclass
class Config:
    root: Path
    topics: list[Topic] = field(default_factory=list)
    # Similarity thresholds for topic suggestion. Lower = more permissive reuse.
    # If best existing topic similarity >= high, auto-suggest it without proposing a new one.
    # If best similarity < medium, propose a new topic (but still show existing).
    topic_sim_high: float = 0.55
    topic_sim_medium: float = 0.35
    # Anthropic model for summaries
    summary_model: str = "claude-haiku-4-5"
    # sentence-transformers model (downloaded on first use, cached)
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    server_host: str = "127.0.0.1"
    server_port: int = 8765

    # Derived paths
    @property
    def papers_dir(self) -> Path:
        return self.root / "papers"

    @property
    def meta_dir(self) -> Path:
        return self.root / "meta"

    @property
    def notes_dir(self) -> Path:
        return self.root / "notes"

    @property
    def index_dir(self) -> Path:
        return self.root / "index"

    @property
    def db_path(self) -> Path:
        return self.index_dir / "knowledge.db"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def models_cache_dir(self) -> Path:
        return self.root / "models"

    @property
    def config_path(self) -> Path:
        return self.root / "config.yml"

    def topic_names(self) -> list[str]:
        return [t.name for t in self.topics]

    def get_topic(self, name: str) -> Topic | None:
        for t in self.topics:
            if t.name == name:
                return t
        return None

    def add_topic(self, topic: Topic) -> None:
        if self.get_topic(topic.name):
            return
        self.topics.append(topic)
        self.save()

    def save(self) -> None:
        data = {
            "topics": [{"name": t.name, "description": t.description} for t in self.topics],
            "topic_sim_high": self.topic_sim_high,
            "topic_sim_medium": self.topic_sim_medium,
            "summary_model": self.summary_model,
            "embed_model": self.embed_model,
            "server_host": self.server_host,
            "server_port": self.server_port,
        }
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(yaml.safe_dump(data, sort_keys=False))


DEFAULT_TOPICS = [
    Topic("llm-agents", "autonomous agents, multi-agent systems, agentic workflows"),
    Topic("llm-reasoning", "chain-of-thought, planning, tool use, problem solving"),
    Topic("routing", "model routing, mixture-of-experts, selection policies"),
    Topic("evaluation", "benchmarks, eval methodology, human evaluation"),
    Topic("alignment", "rlhf, safety, preference learning, red-teaming"),
    Topic("training", "pretraining, fine-tuning, optimization, data curation"),
    Topic("retrieval", "rag, embeddings, vector search, knowledge injection"),
    Topic("efficiency", "quantization, distillation, inference speedup"),
    Topic("multimodal", "vision-language, audio, video models"),
    Topic("systems", "serving, infrastructure, distributed training"),
    Topic("uncategorized", "fallback bucket"),
]


def ensure_tree(root: Path) -> None:
    """Create the knowledge directory tree."""
    for sub in ("papers", "meta", "notes", "index", "logs", "models"):
        (root / sub).mkdir(parents=True, exist_ok=True)


def load_config(root: Path | None = None) -> Config:
    """Load config from disk, creating defaults if missing."""
    if root is None:
        root = DEFAULT_ROOT
    root = Path(root).expanduser().resolve()
    ensure_tree(root)

    cfg_path = root / "config.yml"
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text()) or {}
        topics = [Topic(**t) for t in data.get("topics", [])]
        if not topics:
            topics = list(DEFAULT_TOPICS)
        cfg = Config(
            root=root,
            topics=topics,
            topic_sim_high=data.get("topic_sim_high", 0.55),
            topic_sim_medium=data.get("topic_sim_medium", 0.35),
            summary_model=data.get("summary_model", "claude-haiku-4-5"),
            embed_model=data.get("embed_model", "sentence-transformers/all-MiniLM-L6-v2"),
            server_host=data.get("server_host", "127.0.0.1"),
            server_port=data.get("server_port", 8765),
        )
    else:
        cfg = Config(root=root, topics=list(DEFAULT_TOPICS))
        cfg.save()

    return cfg
