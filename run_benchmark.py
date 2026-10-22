"""Run the full benchmark and write every artefact to outputs/.

For each task: run the multi-agent pipeline (which retrieves the evidence),
then run the single-agent baseline on the same evidence, then score both
answers with the fixed mechanical criteria in src/scoring.py.

Usage:
    python run_benchmark.py --model /path/to/model.gguf [--tasks id1,id2]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.llm import LocalLLM
from src.orchestrator import run_baseline, run_multi_agent
from src.scoring import score_answer
from src.tasks import TASKS

# Stated assumption for the dollar estimate only. The measured quantities
# are tokens and seconds; the dollar figure converts total wall time using
# an assumed price of USD 0.08 per hour for a 2 vCPU / 8 GB cloud VM.
ASSUMED_USD_PER_VM_HOUR = 0.08


def summarise(runs: list[dict]) -> dict:
    n = len(runs)
    successes = sum(1 for r in runs if r["score"]["success"])
    total_wall = sum(r["wall_seconds"] for r in runs)
    total_tokens = sum(r["usage"]["total_tokens"] for r in runs)
    return {
        "tasks": n,
        "tasks_succeeded": successes,
        "task_completion_rate": round(successes / n, 3) if n else 0.0,
        "mean_fact_coverage": round(
            statistics.mean(r["score"]["fact_coverage"] for r in runs), 3
        )
        if n
        else 0.0,
        "mean_wall_seconds_per_task": round(total_wall / n, 2) if n else 0.0,
        "total_wall_seconds": round(total_wall, 2),
        "mean_tokens_per_task": round(total_tokens / n, 1) if n else 0.0,
        "total_tokens": total_tokens,
        "estimated_usd_total": round(total_wall / 3600 * ASSUMED_USD_PER_VM_HOUR, 4),
        "estimated_usd_per_task": round(
            total_wall / 3600 * ASSUMED_USD_PER_VM_HOUR / n, 4
        )
        if n
        else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--tasks", default="")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
    tasks = [t for t in TASKS if not wanted or t.id in wanted]

    llm = LocalLLM(model_path=args.model)
    results: list[dict] = []
    log_lines: list[str] = []

    for task in tasks:
        task_dir = out_dir / task.id
        task_dir.mkdir(parents=True, exist_ok=True)
        multi_path = task_dir / "multi_agent.json"
        base_path = task_dir / "single_agent.json"
        if multi_path.exists() and base_path.exists():
            # Resume support: a task with both result files is done and is
            # never re-run, so an interrupted benchmark can be restarted.
            results.append(json.loads(multi_path.read_text(encoding="utf-8")))
            results.append(json.loads(base_path.read_text(encoding="utf-8")))
            log_lines.append(f"[{time.strftime('%H:%M:%S')}] task {task.id} skipped (already complete)")
            print(f"task {task.id}: already complete, skipped", flush=True)
            continue
        log_lines.append(f"[{time.strftime('%H:%M:%S')}] task {task.id} start")
        print(f"task {task.id}: multi-agent...", flush=True)
        multi = run_multi_agent(llm, task, task_dir)
        multi["score"] = score_answer(task, multi["answer"], multi["pages"])
        print(f"task {task.id}: baseline...", flush=True)
        base = run_baseline(llm, task, multi["pages"])
        base["score"] = score_answer(task, base["answer"], base["pages"])

        for run in (multi, base):
            record = {
                "system": run["system"],
                "task_id": run["task_id"],
                "question": task.question,
                "answer": run["answer"],
                "wall_seconds": run["wall_seconds"],
                "usage": run["usage"],
                "score": run["score"],
                "transcript": run["transcript"],
            }
            results.append(record)
            path = task_dir / f"{run['system']}.json"
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        log_lines.append(
            f"[{time.strftime('%H:%M:%S')}] task {task.id} done "
            f"multi success={multi['score']['success']} wall={multi['wall_seconds']}s "
            f"base success={base['score']['success']} wall={base['wall_seconds']}s"
        )
        print(
            f"task {task.id}: multi={'OK' if multi['score']['success'] else 'FAIL'} "
            f"base={'OK' if base['score']['success'] else 'FAIL'}",
            flush=True,
        )

    summary = {
        "model_file": Path(args.model).name,
        "machine": f"{platform.machine()} / {platform.platform()}",
        "assumed_usd_per_vm_hour": ASSUMED_USD_PER_VM_HOUR,
        "multi_agent": summarise([r for r in results if r["system"] == "multi_agent"]),
        "single_agent": summarise([r for r in results if r["system"] == "single_agent"]),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
