"""Tavily web search component for live internet grounding."""

from __future__ import annotations

import re
from typing import Any

import httpx

from neuroroute.contracts import EvidenceItem

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

_LIVE_WEB_PATTERN = re.compile(
    r"\b("
    r"search the web|web search|look up online|google|tavily|"
    r"latest|recent|current|today|tonight|yesterday|this week|this month|this year|"
    r"news|headlines|weather|forecast|stock price|share price|exchange rate|live score|"
    r"release date|released in|who is the current|president of|ceo of|price of|"
    r"2025|2026"
    r")\b",
    re.IGNORECASE,
)


class WebSearchError(RuntimeError):
    """Raised when Tavily web search cannot be executed."""


def prompt_needs_web_search(prompt: str) -> bool:
    """Heuristic check for whether a prompt asks for live or up-to-date web information."""
    return bool(_LIVE_WEB_PATTERN.search(prompt))


async def search_web_tavily(
    *,
    query: str,
    api_key: str,
    max_results: int = 5,
    search_depth: str = "basic",
    timeout_seconds: float = 15.0,
    client: httpx.AsyncClient | None = None,
) -> list[EvidenceItem]:
    """Run a Tavily web search and normalize results into EvidenceItem records."""
    if not api_key or not api_key.strip():
        raise WebSearchError("TAVILY_API_KEY is not configured in .env.")

    payload: dict[str, Any] = {
        "api_key": api_key.strip(),
        "query": query.strip(),
        "search_depth": search_depth,
        "max_results": max(1, min(10, int(max_results))),
        "include_answer": False,
        "include_raw_content": False,
    }

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_seconds)
    try:
        resp = await http.post(TAVILY_SEARCH_URL, json=payload, timeout=timeout_seconds)
        if resp.status_code == 401:
            raise WebSearchError("Tavily API key was rejected (401 Unauthorized).")
        if resp.status_code == 429:
            raise WebSearchError("Tavily rate limit exceeded (429).")
        if resp.status_code >= 400:
            raise WebSearchError(f"Tavily search failed with HTTP {resp.status_code}.")
        data = resp.json()
    except httpx.TimeoutException as exc:
        raise WebSearchError("Tavily web search timed out.") from exc
    except httpx.HTTPError as exc:
        raise WebSearchError(f"Tavily network error: {exc}") from exc
    finally:
        if owns_client:
            await http.aclose()

    raw_results = data.get("results") or []
    items: list[EvidenceItem] = []
    for idx, entry in enumerate(raw_results, start=1):
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "Web Result").strip()
        url = str(entry.get("url") or "").strip()
        content = str(entry.get("content") or "").strip()
        score_raw = entry.get("score")
        score = float(score_raw) if isinstance(score_raw, (int, float)) else None
        snippet = f"{title}\n{content}".strip() if content else title
        items.append(
            EvidenceItem(
                evidence_id=f"web:{idx}",
                source_type="web",
                text=snippet[:1200],
                source_location=url or None,
                score=score,
                metadata={
                    "title": title,
                    "url": url,
                    "provider": "tavily",
                },
            )
        )
    return items
