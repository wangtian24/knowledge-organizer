"""Conservative topic suggestion.

Philosophy: reuse existing topics whenever the paper plausibly fits. Only
propose a new topic when none of the existing ones are close. Always give the
user a clear view of similarities so they can override.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from .config import Config
from .embed import embed_one
from .index import topic_vectors


@dataclass
class TopicSuggestion:
    topic: str  # topic name
    score: float  # cosine similarity (0..1)
    is_new: bool  # True if this is a proposed new topic
    reason: str  # human-readable explanation
    description: str = ""  # description for new topics


def _centroids(
    conn: sqlite3.Connection,
    *,
    config: Config,
    include_description_seed: bool = True,
) -> dict[str, np.ndarray]:
    """Return {topic_name: centroid_vector}.

    If a topic has no papers yet, fall back to an embedding of its description
    so the topic still ranks meaningfully — prevents cold-start from always
    proposing new topics.
    """
    per_topic = topic_vectors(conn)
    centroids: dict[str, np.ndarray] = {}
    for topic, vecs in per_topic.items():
        arr = np.stack(vecs)
        mean = arr.mean(axis=0)
        n = float(np.linalg.norm(mean))
        centroids[topic] = mean / n if n > 0 else mean

    if include_description_seed:
        missing = [t for t in config.topics if t.name not in centroids and (t.description or t.name)]
        if missing:
            seeds = [f"{t.name}: {t.description}" if t.description else t.name for t in missing]
            seed_vecs = _safe_embed_batch(seeds, config=config)
            for t, v in zip(missing, seed_vecs, strict=False):
                centroids[t.name] = v
    return centroids


def _safe_embed_batch(texts: list[str], *, config: Config) -> list[np.ndarray]:
    """Embed a list of short strings; returns zero-vectors on failure."""
    from .embed import embed_texts

    try:
        arr = embed_texts(texts, model_name=config.embed_model, cache_dir=config.models_cache_dir)
        return [arr[i] for i in range(arr.shape[0])]
    except Exception:
        return [np.zeros(384, dtype=np.float32) for _ in texts]


def suggest_topics(
    *,
    conn: sqlite3.Connection,
    config: Config,
    title: str,
    abstract: str,
    summary: str = "",
    top_k: int = 3,
) -> list[TopicSuggestion]:
    """Return a ranked list of topic suggestions.

    The list always contains existing topics (ranked by similarity). A new-topic
    proposal is appended only if the best existing similarity is below
    `config.topic_sim_high`.
    """
    text = " ".join(filter(None, [title, summary or abstract]))[:4000]
    try:
        q = embed_one(text, model_name=config.embed_model, cache_dir=config.models_cache_dir)
    except Exception:
        q = np.zeros(384, dtype=np.float32)

    centroids = _centroids(conn, config=config)
    scored: list[tuple[str, float]] = []
    for name, c in centroids.items():
        na = float(np.linalg.norm(q))
        nb = float(np.linalg.norm(c))
        sim = float(np.dot(q, c) / (na * nb)) if na > 0 and nb > 0 else 0.0
        scored.append((name, sim))
    scored.sort(key=lambda x: x[1], reverse=True)

    suggestions = []
    top_existing = scored[:top_k] if scored else []
    for name, sim in top_existing:
        if sim >= config.topic_sim_high:
            reason = f"strong match to existing ({sim:.2f} ≥ {config.topic_sim_high})"
        elif sim >= config.topic_sim_medium:
            reason = f"reasonable match to existing ({sim:.2f})"
        else:
            reason = f"weak match ({sim:.2f})"
        suggestions.append(TopicSuggestion(topic=name, score=sim, is_new=False, reason=reason))

    # Only propose a new topic if the best existing match is weak.
    best_score = scored[0][1] if scored else 0.0
    if best_score < config.topic_sim_high:
        proposed_name = _propose_new_topic_name(title=title, abstract=abstract, summary=summary, config=config)
        if proposed_name and proposed_name not in {t.name for t in config.topics}:
            suggestions.append(
                TopicSuggestion(
                    topic=proposed_name,
                    score=0.0,
                    is_new=True,
                    reason=(
                        f"best existing is only {best_score:.2f} < threshold {config.topic_sim_high}; "
                        "consider creating a new topic"
                    ),
                    description=_propose_description(title=title, abstract=abstract),
                )
            )

    return suggestions


def _propose_new_topic_name(
    *, title: str, abstract: str, summary: str, config: Config
) -> str:
    """Use Claude (if key present) to propose a short topic name. Else keyword fallback."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
            existing_names = ", ".join(t.name for t in config.topics)
            prompt = f"""\
I'm categorizing a research paper into a personal library. The existing topic folders are:
{existing_names}

The paper does NOT fit well into any of those. Suggest ONE short topic name (2-4 words, lowercase, hyphen-separated, e.g. "llm-reasoning" or "vision-language") that would make a good new folder. Prefer broad buckets over narrow ones. Respond with ONLY the topic name, no punctuation, no quotes.

Title: {title}
Abstract: {abstract[:1500]}
Summary: {summary[:1500]}
"""
            resp = client.messages.create(
                model=config.summary_model,
                max_tokens=30,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
            # Sanitize
            name = re.sub(r"[^a-z0-9\-]", "-", text.lower()).strip("-")
            name = re.sub(r"-+", "-", name)
            if name and len(name) <= 40:
                return name
        except Exception:
            pass

    return _keyword_fallback_name(title + " " + abstract)


def _keyword_fallback_name(text: str) -> str:
    """Very simple fallback: take two salient words from the text."""
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "into", "using",
        "based", "via", "paper", "model", "models", "method", "methods",
    }
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    picked = [w for w in words if w not in stop][:2]
    return "-".join(picked) if len(picked) >= 2 else "misc"


def _propose_description(*, title: str, abstract: str) -> str:
    snippet = abstract[:140].replace("\n", " ").strip()
    return snippet or title
