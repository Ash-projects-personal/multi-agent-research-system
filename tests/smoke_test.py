"""Smoke test: plumbing only, NOT a benchmark and never used for numbers.

Checks that the scorer and URL handling behave: a hand-written answer that
contains the required facts and cites a fetched page must score as a
success, and the same answer with the citation removed must not. This runs
offline and calls no model. Reported benchmark numbers come only from
run_benchmark.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval import Page
from src.scoring import score_answer
from src.tasks import TASKS


def main() -> int:
    task = next(t for t in TASKS if t.id == "apollo11")
    page = Page(
        title="Apollo 11",
        url="https://en.wikipedia.org/wiki/Apollo_11",
        text="Apollo 11 landed in 1969. Neil Armstrong and Buzz Aldrin walked "
        "on the Moon. The lunar module was named Eagle.",
    )
    good = (
        "Neil Armstrong and Buzz Aldrin landed in 1969 in the lunar module Eagle.\n"
        "Sources: https://en.wikipedia.org/wiki/Apollo_11"
    )
    no_cite = "Neil Armstrong and Buzz Aldrin landed in 1969 in the lunar module Eagle."
    s_good = score_answer(task, good, [page])
    s_bad = score_answer(task, no_cite, [page])
    assert s_good["success"], s_good
    assert not s_bad["success"], s_bad
    print("smoke test passed: scorer rewards a cited, complete answer and "
          "rejects the same answer without a citation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
