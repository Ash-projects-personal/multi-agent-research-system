"""Real retrieval against the Wikipedia API.

The Researcher agent is this module. It searches Wikipedia, fetches the
plain text extracts of the top results, and saves every fetched page to
disk as a snapshot so that any citation in a final answer can be checked
against the exact text the system actually saw.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "multi-agent-research-system/1.0 (portfolio project)"}
MAX_CHARS_PER_PAGE = 3500


@dataclass
class Page:
    title: str
    url: str
    text: str


def _get(params: dict) -> dict:
    params = {**params, "format": "json"}
    resp = requests.get(API, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def search_titles(query: str, limit: int = 3) -> list[str]:
    data = _get(
        {"action": "query", "list": "search", "srsearch": query, "srlimit": limit}
    )
    return [hit["title"] for hit in data.get("query", {}).get("search", [])]


def fetch_page(title: str) -> Page | None:
    data = _get(
        {
            "action": "query",
            "prop": "extracts|info",
            "explaintext": 1,
            "inprop": "url",
            "titles": title,
            "redirects": 1,
        }
    )
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        text = (page.get("extract") or "").strip()
        if not text:
            return None
        text = re.sub(r"\n{3,}", "\n\n", text)[:MAX_CHARS_PER_PAGE]
        return Page(title=page.get("title", title), url=page.get("fullurl", ""), text=text)
    return None


def retrieve(queries: list[str], snapshot_dir: Path, per_query: int = 2) -> list[Page]:
    """Search each query, fetch pages, dedupe, and snapshot what was fetched."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, Page] = {}
    order: list[str] = []
    for query in queries:
        try:
            titles = search_titles(query, limit=per_query)
        except requests.RequestException:
            continue
        for title in titles:
            if title in seen:
                continue
            try:
                page = fetch_page(title)
            except requests.RequestException:
                page = None
            if page is None:
                continue
            seen[title] = page
            order.append(title)
            time.sleep(0.2)
    pages = [seen[t] for t in order]
    snap = [
        {"title": p.title, "url": p.url, "chars": len(p.text), "text": p.text}
        for p in pages
    ]
    (snapshot_dir / "evidence.json").write_text(
        json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return pages


def page_relevance(question: str, queries: list[str], page: Page) -> int:
    """Deterministic term-overlap score, the way a simple ranker works.

    Title matches count double because a page titled with the query terms
    is usually the on-topic one. Used to order pages and to decide which
    pages the evidence block spends its budget on.
    """
    terms = set(re.findall(r"[a-z0-9]+", (question + " " + " ".join(queries)).lower()))
    terms = {t for t in terms if len(t) > 2}
    title_terms = set(re.findall(r"[a-z0-9]+", page.title.lower()))
    text_terms = set(re.findall(r"[a-z0-9]+", page.text.lower()))
    return 2 * len(terms & title_terms) + len(terms & text_terms)


def rank_pages(question: str, queries: list[str], pages: list[Page]) -> list[Page]:
    return sorted(pages, key=lambda p: page_relevance(question, queries, p), reverse=True)


def evidence_block(pages: list[Page], char_budget: int = 3600) -> str:
    """Format fetched pages as one evidence string for a prompt.

    The budget is shared across pages instead of letting the first page
    eat all of it, so a weak first hit cannot starve the relevant pages.
    Pages are expected to arrive ranked by relevance.
    """
    if not pages:
        return ""
    share = max(500, char_budget // len(pages))
    parts: list[str] = []
    for p in pages:
        parts.append(f"### {p.title}\nSource: {p.url}\n{p.text[:share]}")
    return "\n\n".join(parts)
