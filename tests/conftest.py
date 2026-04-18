"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from knowledge_organizer.config import DEFAULT_TOPICS, Config, ensure_tree


@pytest.fixture
def tmp_config(tmp_path: Path) -> Config:
    ensure_tree(tmp_path)
    cfg = Config(root=tmp_path, topics=list(DEFAULT_TOPICS))
    cfg.save()
    return cfg
