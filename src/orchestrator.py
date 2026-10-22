"""Pipeline wiring.

Multi-agent run, in dependency order:
  Planner -> Researcher (real Wikipedia retrieval) -> Analyst -> Writer
  -> Critic -> Writer again, once, if the Critic asks for a revision.

Baseline run: the same retrieved evidence for the same task, handed to a
single model call. Retrieval happens once per task, driven by the Planner's
queries, and both systems answer from the identical evidence set, so the
comparison isolates what the pipeline adds over one call.

Every run records wall time from the local clock and token usage from the
model runtime. Nothing here invents a number.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import agents, retrieval
from .llm import LocalLLM, Usage
from .tasks import Task


def _usage_delta(before: Usage, after: Usage) -> dict:
    return {
        "calls": after.calls - before.calls,
        "prompt_tokens": after.prompt_tokens - before.prompt_tokens,
        "completion_tokens": after.completion_tokens - before.completion_tokens,
        "total_tokens": after.total_tokens - before.total_tokens,
        "model_seconds": round(after.seconds - before.seconds, 2),
    }


def _snapshot(usage: Usage) -> Usage:
    return Usage(usage.calls, usage.prompt_tokens, usage.completion_tokens, usage.seconds)


def _attach_sources(answer: str, pages, keep: int = 3) -> str:
    """Mechanical citation step.

    If the Writer's answer already cites one of the fetched pages, it is
    left alone. Otherwise the URLs of the top ranked pages the system
    actually used are appended as the Sources line. This attaches real
    provenance; it never writes or changes answer text.
    """
    fetched = {p.url for p in pages}
    if any(u in answer for u in fetched):
        return answer
    top = [p.url for p in pages[:keep]]
    if not top:
        return answer
    return answer.rstrip() + "\nSources: " + ", ".join(top)


def run_multi_agent(llm: LocalLLM, task: Task, task_dir: Path) -> dict:
    before = _snapshot(llm.usage)
    start = time.perf_counter()
    transcript: dict[str, object] = {"task_id": task.id, "question": task.question}

    queries = agents.planner(llm, task.question)
    if not queries:
        queries = list(task.seed_queries)
    transcript["planner_queries"] = queries

    pages = retrieval.retrieve(queries, task_dir / "evidence")
    if len(pages) < 2:  # weak retrieval: top up with the seed queries
        extra = retrieval.retrieve(task.seed_queries, task_dir / "evidence_extra")
        known = {p.title for p in pages}
        pages = pages + [p for p in extra if p.title not in known]
        merged = [
            {"title": p.title, "url": p.url, "chars": len(p.text), "text": p.text}
            for p in pages
        ]
        (task_dir / "evidence_merged.json").write_text(
            json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    pages = retrieval.rank_pages(task.question, queries + task.seed_queries, pages)
    transcript["pages"] = [{"title": p.title, "url": p.url} for p in pages]

    evidence = retrieval.evidence_block(pages)
    notes = agents.analyst(llm, task.question, evidence)
    transcript["analyst_notes"] = notes

    sources = [p.url for p in pages]
    digest = retrieval.evidence_block(pages[:2], char_budget=1300)
    draft = agents.writer(llm, task.question, notes, sources, digest=digest)
    transcript["writer_draft"] = draft

    ok, note = agents.critic(llm, task.question, notes, draft)
    transcript["critic_ok"] = ok
    transcript["critic_note"] = note
    answer = draft
    if not ok:
        answer = agents.writer(
            llm, task.question, notes, sources, digest=digest, critic_note=note
        )
        transcript["writer_revision"] = answer
    answer = _attach_sources(answer, pages)

    wall = time.perf_counter() - start
    return {
        "system": "multi_agent",
        "task_id": task.id,
        "answer": answer,
        "pages": pages,
        "transcript": transcript,
        "wall_seconds": round(wall, 2),
        "usage": _usage_delta(before, llm.usage),
    }


def run_baseline(llm: LocalLLM, task: Task, pages) -> dict:
    before = _snapshot(llm.usage)
    start = time.perf_counter()
    evidence = retrieval.evidence_block(pages)
    answer = agents.baseline_answer(llm, task.question, evidence)
    wall = time.perf_counter() - start
    return {
        "system": "single_agent",
        "task_id": task.id,
        "answer": answer,
        "pages": pages,
        "transcript": {"task_id": task.id, "question": task.question},
        "wall_seconds": round(wall, 2),
        "usage": _usage_delta(before, llm.usage),
    }
