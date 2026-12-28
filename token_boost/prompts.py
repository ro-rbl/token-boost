"""Shared unseen engineering benchmark prompts for apples-to-apples speed & acceptance tests.

Both the local M4 llama.cpp speculative benchmark and the Colab T4 Medusa head benchmark
evaluate on this exact prompt suite so acceptance rates and speedups are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchPrompt:
    id: str
    category: str
    user_prompt: str


BENCHMARK_PROMPTS: tuple[BenchPrompt, ...] = (
    BenchPrompt(
        id="py_lru_ttl",
        category="python_algo",
        user_prompt=(
            "Write a clean Python class `TTLCache` using `collections.OrderedDict` that "
            "supports `get(key, now)` and `put(key, value, ttl, now)` with capacity eviction "
            "that removes expired entries before evicting the least-recently-used live key. "
            "Include type hints and concise docstrings."
        ),
    ),
    BenchPrompt(
        id="py_token_bucket",
        category="python_algo",
        user_prompt=(
            "Implement a thread-safe Python `TokenBucket` rate limiter class with `rate` "
            "(tokens per second), `capacity`, `allow(cost=1.0)`, and `wait_time(cost=1.0)` "
            "using `time.monotonic` and `threading.Lock`."
        ),
    ),
    BenchPrompt(
        id="fastapi_crud",
        category="backend_api",
        user_prompt=(
            "Write a FastAPI router with Pydantic v2 models for managing background jobs: "
            "`POST /jobs`, `GET /jobs/{job_id}`, and `DELETE /jobs/{job_id}` using an "
            "in-memory dict store and proper 404/409 HTTPException responses."
        ),
    ),
    BenchPrompt(
        id="pytest_suite",
        category="unit_tests",
        user_prompt=(
            "Write a concise `pytest` test file covering a `parse_duration(text: str) -> int` "
            "function that parses strings like '30s', '5m', '2h', '1h30m' into seconds and "
            "raises ValueError on negative, empty, or malformed inputs. Use `@pytest.mark.parametrize`."
        ),
    ),
    BenchPrompt(
        id="sql_window",
        category="sql_data",
        user_prompt=(
            "Write a PostgreSQL query using CTEs and window functions to compute, for each "
            "customer_id, their total spend in the last 30 days, their rolling 3-order average "
            "amount, and their rank within their country by 30-day spend."
        ),
    ),
    BenchPrompt(
        id="json_schema_refactor",
        category="structured_io",
        user_prompt=(
            "Write a Python function `normalize_events(records: list[dict]) -> list[dict]` "
            "that validates required keys ('id', 'ts', 'kind'), drops duplicates by 'id' "
            "keeping the newest 'ts', sorts by ('ts', 'id'), and returns clean dicts."
        ),
    ),
    BenchPrompt(
        id="bugfix_patch",
        category="debugging",
        user_prompt=(
            "The following Python function is supposed to merge overlapping closed intervals "
            "`[(start, end), ...]` without mutating the input list, but it has two bugs:\n"
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    intervals.sort()\n"
            "    out = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s < out[-1][1]:\n"
            "            out[-1] = (out[-1][0], e)\n"
            "        else:\n"
            "            out.append((s, e))\n"
            "    return out\n"
            "```\n"
            "Explain the bugs briefly and provide the fixed function."
        ),
    ),
    BenchPrompt(
        id="explain_spec_decoding",
        category="technical_prose",
        user_prompt=(
            "In 6 concise bullet points, explain why local LLM generation on Apple Silicon "
            "is memory-bandwidth bound during token generation and how speculative decoding "
            "preserves exact mathematical equivalence to the target model."
        ),
    ),
)


def format_chatml(
    user_prompt: str,
    *,
    system_prompt: str = "You are a concise, precise software engineer.",
    disable_qwen3_think: bool = False,
) -> str:
    """Format a prompt in Qwen ChatML format."""
    assistant_prefix = "<think>\n</think>\n" if disable_qwen3_think else ""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )
