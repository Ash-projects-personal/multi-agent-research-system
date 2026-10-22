"""Run one ad hoc question through the multi-agent pipeline.

Usage:
    python run_task.py --model /path/to/model.gguf "Your research question?"
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.llm import LocalLLM
from src.orchestrator import run_multi_agent
from src.tasks import Task


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("question")
    args = ap.parse_args()

    llm = LocalLLM(model_path=args.model)
    task = Task(id="adhoc", question=args.question, seed_queries=[args.question], facts=[])
    with tempfile.TemporaryDirectory() as tmp:
        result = run_multi_agent(llm, task, Path(tmp))
    print(result["answer"])
    print(
        f"\n[{result['wall_seconds']}s wall, {result['usage']['total_tokens']} tokens, "
        f"{len(result['pages'])} pages retrieved]",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
