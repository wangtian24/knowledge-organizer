"""Generate concise summaries of papers via Anthropic (graceful if no key)."""

from __future__ import annotations

import os

SUMMARY_PROMPT = """\
You are summarizing a research paper for a technical reader who will later search their own library for it.

Write a single paragraph (80-150 words) that covers:
1. The core problem being addressed
2. The key idea or technique proposed
3. The main result or claim
4. What makes this work distinct

Be concrete and technical — use the paper's own terminology. Do not hedge, do not say "the paper", just state the substance. No bullet points, no markdown headers, no preamble like "Summary:".

Title: {title}

Abstract:
{abstract}

Full text (may be truncated):
{fulltext}
"""


def generate_summary(
    *,
    title: str,
    abstract: str,
    fulltext: str,
    model: str = "claude-haiku-4-5",
    max_fulltext_chars: int = 12_000,
) -> str:
    """Return a short LLM-generated summary, or "" if the API is unavailable."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return ""

    try:
        import anthropic
    except ImportError:
        return ""

    truncated = fulltext[:max_fulltext_chars]
    prompt = SUMMARY_PROMPT.format(title=title, abstract=abstract, fulltext=truncated)

    client = anthropic.Anthropic(api_key=api_key)
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        return "\n".join(parts).strip()
    except Exception:
        return ""
