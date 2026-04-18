"""Topic suggestion — conservative toward existing topics."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from knowledge_organizer.index import connect, upsert_paper
from knowledge_organizer.models import Paper
from knowledge_organizer.topics import suggest_topics


def _seed_paper(conn, pid, topic, embed):
    p = Paper(paper_id=pid, title="t", abstract="a", topic=topic, pdf_path=f"papers/{topic}/{pid}.pdf")
    upsert_paper(conn, p, fulltext="", embedding=embed)


def test_conservative_reuses_existing(tmp_config):
    """When paper embedding matches an existing topic centroid, it's proposed; no new topic added."""
    conn = connect(tmp_config.db_path)
    # Seed two papers in 'llm-agents' with a consistent embedding
    vec_agents = np.ones(384, dtype=np.float32) / np.sqrt(384)
    _seed_paper(conn, "p1", "llm-agents", vec_agents)
    _seed_paper(conn, "p2", "llm-agents", vec_agents)

    # New paper has the same embedding → should match llm-agents
    with patch("knowledge_organizer.topics.embed_one", return_value=vec_agents):
        suggestions = suggest_topics(
            conn=conn,
            config=tmp_config,
            title="Another agent paper",
            abstract="About agents.",
            summary="",
        )
    assert suggestions[0].topic == "llm-agents"
    assert suggestions[0].is_new is False
    assert suggestions[0].score > 0.9
    # No "new topic" proposal since best existing is above threshold
    assert not any(s.is_new for s in suggestions)


def test_proposes_new_when_far_from_all(tmp_config):
    """When embedding is orthogonal to existing topics, propose a new one."""
    conn = connect(tmp_config.db_path)
    vec_agents = np.array([1] + [0] * 383, dtype=np.float32)
    _seed_paper(conn, "p1", "llm-agents", vec_agents)

    orthogonal = np.array([0] * 200 + [1] + [0] * 183, dtype=np.float32)
    with (
        patch("knowledge_organizer.topics.embed_one", return_value=orthogonal),
        patch("knowledge_organizer.topics._propose_new_topic_name", return_value="quantum-bio"),
    ):
        suggestions = suggest_topics(
            conn=conn,
            config=tmp_config,
            title="Unrelated subject",
            abstract="About something else entirely.",
            summary="",
        )
    # Existing topics present + one new suggestion at end
    new_suggestions = [s for s in suggestions if s.is_new]
    assert len(new_suggestions) == 1
    assert new_suggestions[0].topic == "quantum-bio"
