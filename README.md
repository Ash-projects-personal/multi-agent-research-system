# Multi-Agent Research System

I built this to answer a question I could not answer honestly with my first version of the project: does splitting research work across specialized agents actually help, or does it just cost more calls? The first version reported numbers I had never measured. This version measures everything it reports, on a small local model, with the full run artefacts committed under `outputs/`.

## What it does

Give it a research question with several parts. Five agents work on it in order:

1. **Planner** (model call) turns the question into Wikipedia search queries.
2. **Researcher** (code, not a model call) runs those queries against the Wikipedia API, fetches the real pages, and saves a snapshot of every page to disk.
3. **Analyst** (model call) extracts facts from the fetched pages, one bullet per fact, tagged with the page it came from.
4. **Writer** (model call) writes the final answer from the Analyst's notes plus a short digest of the top ranked pages, and cites the source URLs.
5. **Critic** (model call) checks the draft against the question. If it says something is missing, the Writer revises once.

Retrieved pages are ranked by a simple term overlap score before anyone reads them, and the evidence budget is shared across pages so one bad search hit cannot starve the good ones. If the Writer forgets to cite anything, the pipeline appends the URLs of the top ranked pages it actually used. That step only attaches provenance. It never writes answer text.

There is also a single-agent baseline: the same question, the same retrieved evidence, one model call, no pipeline. Both systems are scored by the same fixed rules.

## The model and the machine

Everything runs locally. No API key, no cloud calls except Wikipedia.

- Model: Qwen2.5-0.5B-Instruct, Q4_K_M GGUF, run with llama.cpp through llama-cpp-python.
- Machine for the reported run: a shared 2 vCPU x86_64 Linux VM with about 8 GB of RAM and no GPU. The machine was shared with other work during the run, so the wall times below are slower than a quiet machine would give. Token counts are not affected by that.
- The model is small and it shows. Answers miss facts and the Critic sometimes waves through a bad draft. I report the numbers as they came out.

## The benchmark

18 questions in `src/tasks.py`, each with several parts (who, when, where, what), each with the facts a correct answer must contain. The criteria were fixed before the run and are checked mechanically: a fact counts as found if one of its accepted forms appears in the answer, a citation counts if it points at a page the Researcher actually fetched, and a citation counts as grounded if that page's text contains at least one required fact. A task succeeds only if every required fact is found and a grounded citation is present.

Both systems ran every task once, end to end, on the same retrieved evidence per task. Per task I recorded the answer, the full agent transcript, the scoring, wall time from the local clock, and token usage reported by the model runtime. Cost per task is reported in tokens and seconds. The dollar figure is those same seconds priced at an assumed USD 0.08 per hour for a 2 vCPU VM. It is an estimate built on a stated assumption, not a bill.

## Results

I ran the benchmark once, end to end, on 22 October 2026. Both systems ran on all 18 tasks with the same model and the same retrieved evidence.

| | Full pipeline | Single agent baseline |
| --- | --- | --- |
| Tasks passed | 2 of 18 (11.1%) | 1 of 18 (5.6%) |
| Mean fact coverage | 0.708 | 0.278 |
| Mean wall time per task | 267.25 s | 79.63 s |
| Mean tokens per task | 1264 | 506 |
| Estimated cost per task | $0.0059 | $0.0018 |

Passing is strict. An answer has to contain every required fact and cite a fetched page that actually supports one of those facts. Most answers got most of the facts and still failed. Fact coverage is the fairer picture of what a model this small can do. The pipeline found about 71 percent of the required facts on average. The baseline found about 28 percent.

One problem in this run was in my code, not the model. Live retrieval returned no pages at all on 12 of the 18 tasks. The requests failed while the machine was under heavy load from other work. The code does try a second round with different queries, but it never retries a failed request, and in this run both rounds came back empty on those 12 tasks. With no fetched page to cite, they could not pass. The same retrieval code returns pages when I run it on its own. Retrieval needs request retries with backoff before this benchmark can say much more. On the 6 tasks where pages did come back, the pipeline passed 2 and the baseline passed 1. On three of those six the pipeline had a grounded citation in place and missed exactly one required fact.

The pipeline is slower and uses more tokens. It makes four model calls per task instead of one. On this hardware that cost about three times the wall time and bought about two and a half times the fact coverage.

Full per task outputs, scores, evidence snapshots, and the run log are in `outputs/benchmark/`. One note on the run itself: the machine rebooted once partway through. The runner skips any task that already has saved results, so every task still ran exactly once per system. The skips are visible in the run log.

## Run it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Linux users building llama-cpp-python from source need a C++ toolchain.
# A prebuilt CPU wheel index exists:
#   pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# Download the model (about 490 MB):
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

.venv/bin/python run_task.py --model model.gguf "Who wrote On the Origin of Species, when, and what mechanism does it propose?"
.venv/bin/python run_benchmark.py --model model.gguf --out outputs/benchmark
.venv/bin/python tests/smoke_test.py
```

The smoke test only checks the scoring plumbing offline. It calls no model and is never used for any number in this README.

## Layout

- `src/llm.py` local model wrapper with per-call timing and token accounting
- `src/retrieval.py` Wikipedia search, fetch, snapshots, ranking, evidence formatting
- `src/agents.py` Planner, Analyst, Writer, Critic, and the single-call baseline
- `src/orchestrator.py` pipeline wiring, dependency order, one Critic revision loop, citation attachment
- `src/tasks.py` the 18 benchmark tasks with their success criteria
- `src/scoring.py` the mechanical scorer
- `run_benchmark.py` runs both systems on all tasks and writes `outputs/benchmark/`
- `run_task.py` runs one ad hoc question through the pipeline
