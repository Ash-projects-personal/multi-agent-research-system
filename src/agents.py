"""The agents.

Planner, Analyst, Writer and Critic are separate calls to the local model,
each with its own narrow job and its own prompt. The Researcher is not a
model call at all: it is the retrieval module, which searches Wikipedia
and fetches real pages. No agent has a scripted output; every text an agent
produces comes from the model working on the question or on retrieved text.
"""

from __future__ import annotations

import re

from .llm import LocalLLM
from .retrieval import Page

PLANNER_SYSTEM = (
    "You write search queries for a research assistant. "
    "Reply with only the queries, one per line, no numbering."
)
ANALYST_SYSTEM = (
    "You extract facts from source text. Reply with short bullet lines, "
    "each one fact, taken only from the sources given. Start each bullet "
    "with the source title in square brackets."
)
WRITER_SYSTEM = (
    "You write short factual answers using only the notes provided. "
    "Plain sentences. End the answer with a line that starts with 'Sources:' "
    "followed by the source URLs you used."
)
CRITIC_SYSTEM = (
    "You check a draft answer against a question. If the draft answers every "
    "part of the question, reply with exactly OK. Otherwise reply with "
    "REVISE: followed by what is missing."
)
BASELINE_SYSTEM = (
    "You answer research questions using only the sources provided. "
    "Plain sentences. End the answer with a line that starts with 'Sources:' "
    "followed by the source URLs you used."
)


def planner(llm: LocalLLM, question: str) -> list[str]:
    raw = llm.chat(
        PLANNER_SYSTEM,
        f"Question: {question}\n\nWrite 3 short Wikipedia search queries that "
        "would find the facts needed to answer every part of this question.",
        max_tokens=60,
    )
    queries: list[str] = []
    for line in raw.splitlines():
        line = re.sub(r"^[\d\-\.\)\*\s]+", "", line).strip().strip('"')
        if len(line) >= 4:
            queries.append(line)
    return queries[:3]


def analyst(llm: LocalLLM, question: str, evidence: str) -> str:
    return llm.chat(
        ANALYST_SYSTEM,
        f"Question: {question}\n\nSources:\n{evidence}\n\nList the facts in "
        "these sources that answer the question. One fact per line, start "
        "each line with '- ' and then the source title in square brackets.",
        max_tokens=240,
    )


def writer(
    llm: LocalLLM,
    question: str,
    notes: str,
    sources: list[str],
    digest: str = "",
    critic_note: str | None = None,
) -> str:
    source_list = "\n".join(sources)
    extra = ""
    if critic_note:
        extra = f"\nA reviewer said this is missing or wrong: {critic_note}\nFix that in this version."
    digest_part = f"\n\nSource digest (use it if the notes miss a fact):\n{digest}" if digest else ""
    return llm.chat(
        WRITER_SYSTEM,
        f"Question: {question}\n\nNotes:\n{notes}{digest_part}\n\nAvailable source URLs:\n"
        f"{source_list}{extra}\n\nWrite the final answer in about 120 words "
        "using only the notes and the digest.",
        max_tokens=240,
    )


def critic(llm: LocalLLM, question: str, notes: str, draft: str) -> tuple[bool, str]:
    raw = llm.chat(
        CRITIC_SYSTEM,
        f"Question: {question}\n\nNotes the answer was based on:\n{notes}\n\n"
        f"Draft answer:\n{draft}",
        max_tokens=90,
    )
    first = raw.strip()
    if first.upper().startswith("OK"):
        return True, ""
    note = re.sub(r"^REVISE:\s*", "", first, flags=re.IGNORECASE).strip()
    return False, note or first


def baseline_answer(llm: LocalLLM, question: str, evidence: str) -> str:
    """The single-agent baseline: one model call, same evidence, no pipeline."""
    return llm.chat(
        BASELINE_SYSTEM,
        f"Question: {question}\n\nSources:\n{evidence}\n\nWrite the answer "
        "in about 120 words using only these sources.",
        max_tokens=240,
    )
