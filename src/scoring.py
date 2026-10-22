"""Mechanical scoring of final answers against the task criteria.

Fixed rules, applied identically to both systems:
- fact coverage: each required fact counts as found if any of its accepted
  surface forms appears in the answer (case-insensitive).
- citation present: the answer cites at least one URL that the Researcher
  actually fetched for this task.
- citation grounded: at least one cited page's fetched text contains at
  least one required fact, so the citation is not decorative.
- task success: every required fact found, plus a present and grounded
  citation.
"""

from __future__ import annotations

import re

from .retrieval import Page
from .tasks import Task

URL_RE = re.compile(r"https?://[^\s\)\]]+")


def _norm(text: str) -> str:
    return text.lower().replace("-", " ")


def fact_found(answer_norm: str, alternates: list[str]) -> bool:
    return any(_norm(a) in answer_norm for a in alternates)


def score_answer(task: Task, answer: str, pages: list[Page]) -> dict:
    answer_norm = _norm(answer)
    per_fact = [fact_found(answer_norm, group) for group in task.facts]
    fetched_urls = {p.url.rstrip("/") for p in pages}
    cited = [u.rstrip(".,") for u in URL_RE.findall(answer)]
    cited_fetched = [u for u in cited if u.rstrip("/") in fetched_urls]
    grounded = False
    for page in pages:
        if page.url.rstrip("/") in {u.rstrip("/") for u in cited_fetched}:
            page_norm = _norm(page.text)
            if any(fact_found(page_norm, group) for group in task.facts):
                grounded = True
                break
    coverage = sum(per_fact) / len(per_fact) if per_fact else 0.0
    return {
        "facts_found": per_fact,
        "facts_found_count": sum(per_fact),
        "facts_total": len(per_fact),
        "fact_coverage": round(coverage, 3),
        "citation_present": bool(cited_fetched),
        "citation_grounded": grounded,
        "success": all(per_fact) and bool(cited_fetched) and grounded,
    }
