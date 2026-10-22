"""Local model wrapper.

Loads one GGUF model with llama.cpp and exposes a single chat() method.
Every call is timed and its token usage is recorded, because the benchmark
reports measured tokens and measured seconds, never estimates dressed up
as measurements.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from llama_cpp import Llama


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model_seconds": round(self.seconds, 2),
        }


@dataclass
class LocalLLM:
    model_path: str
    n_ctx: int = 4096
    n_threads: int = 2
    usage: Usage = field(default_factory=Usage)
    _llm: Llama = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            verbose=False,
        )

    def chat(self, system: str, user: str, max_tokens: int = 300) -> str:
        start = time.perf_counter()
        out = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.2,
            top_p=0.9,
        )
        elapsed = time.perf_counter() - start
        u = out.get("usage", {}) or {}
        self.usage.add(
            Usage(
                calls=1,
                prompt_tokens=int(u.get("prompt_tokens", 0)),
                completion_tokens=int(u.get("completion_tokens", 0)),
                seconds=elapsed,
            )
        )
        return out["choices"][0]["message"]["content"].strip()
