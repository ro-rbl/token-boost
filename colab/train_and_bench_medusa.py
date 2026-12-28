#!/usr/bin/env python3
"""Self-contained Colab T4 experiment: Train real Medusa Multi-Token Heads from scratch
and benchmark them head-to-head against standard Speculative Draft Decoding on the
exact same target model (Qwen2.5-Coder-1.5B-Instruct) and 8 unseen engineering prompts.

Run via:
    colab run --gpu T4 --timeout 0 colab/train_and_bench_medusa.py

What this proves with real measured data:
1. Authentic Medusa-1 self-distillation: generate target completions from frozen
   Qwen2.5-Coder-1.5B-Instruct (zero distribution shift), cache final hidden states,
   and train 3 lightweight Medusa residual heads (2x ResBlock + RMSNorm -> shared frozen
   lm_head, ~14.2M trainable params = ~28 MB fp16) predicting t+2, t+3, t+4.
2. Exact-equivalence decoding on 8 unseen prompts comparing:
   - Baseline (standard 1-token autoregressive decoding)
   - Untrained Medusa Chain (random-init floor)
   - Trained Medusa Chain (k=3 drafts -> 4 tokens/step max)
   - Trained Medusa Tree (13-node top-k branching tree + custom 4D causal tree mask)
   - Off-the-shelf Qwen2.5-Coder-0.5B-Instruct Speculative Draft (K=4 drafts/step)
3. Reports real tokens/sec, mean accepted tokens/step, per-head top-1/top-5 accuracy,
   peak VRAM, checkpoint footprint, and token-for-token exact match rate vs. baseline.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[medusa {ts} UTC] {msg}", flush=True)


def ensure_deps() -> None:
    needed = []
    for pkg, mod in [("transformers", "transformers"), ("accelerate", "accelerate")]:
        if importlib.util.find_spec(mod) is None:
            needed.append(pkg)
    if needed:
        log(f"Installing missing packages: {needed}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])


ensure_deps()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers.cache_utils import DynamicCache
except Exception:
    DynamicCache = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Prompts: 72 self-distillation train prompts + 8 val prompts (disjoint from test!)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a concise, precise software engineer."

TRAIN_PROMPTS: list[str] = [
    "Write a Python function `chunk_list(items, size)` that yields fixed-size chunks with type hints.",
    "Implement a Python `retry(max_attempts, delay)` decorator with exponential backoff.",
    "Write a Python function to flatten arbitrarily nested lists and tuples without recursion.",
    "Implement a simple in-memory `RingBuffer` class in Python with `append`, `pop`, and `is_full`.",
    "Write a Python function `deep_merge(a, b)` that recursively merges two dicts without mutating inputs.",
    "Implement binary search `lower_bound(nums, target)` and `upper_bound(nums, target)` in Python.",
    "Write a Python context manager `Timer` that records elapsed wall-clock time using `time.perf_counter`.",
    "Implement a Python `Trie` class with `insert`, `search`, and `starts_with` methods.",
    "Write a Python function to parse simple INI config text into a nested dictionary.",
    "Implement a Python `SlidingWindowCounter` for counting events over the last N seconds.",
    "Write a Python function `top_k_frequent(words, k)` using `collections.Counter` and `heapq`.",
    "Implement a Python `UnionFind` (disjoint set) data structure with path compression and union by rank.",
    "Write a Python async helper `gather_with_concurrency(limit, *coros)` using `asyncio.Semaphore`.",
    "Implement a Python `Memoize` class with an optional max cache size using `functools` or `OrderedDict`.",
    "Write a Python function to validate an IPv4 address string without using the `ipaddress` module.",
    "Implement topological sort using Kahn's algorithm in Python and raise ValueError on cycles.",
    "Write a Python dataclass `Pagination` that computes total_pages, has_next, and offset.",
    "Implement a Python generator `read_jsonl(path)` that skips blank lines and yields parsed dicts.",
    "Write a Python function `slugify(text)` that converts titles to lowercase hyphen-separated ASCII slugs.",
    "Implement a Python `CircuitBreaker` class with CLOSED, OPEN, and HALF_OPEN states.",
    "Write a FastAPI endpoint `POST /items` with Pydantic validation and a custom response model.",
    "Write a FastAPI dependency function `require_api_key` that checks the `X-API-Key` header.",
    "Write a FastAPI middleware that logs HTTP method, path, status code, and latency in milliseconds.",
    "Write a FastAPI health check router with `/health/live` and `/health/ready` endpoints.",
    "Write a FastAPI endpoint that streams newline-delimited JSON using `StreamingResponse`.",
    "Write a Pydantic v2 model `UserCreate` with email normalization and password length validation.",
    "Write a Python `sqlite3` helper class that initializes a `tasks` table and supports CRUD operations.",
    "Write a Python `argparse` CLI script with subcommands `init`, `run`, and `status`.",
    "Write a Python function using `subprocess.run` safely with timeouts and captured stdout/stderr.",
    "Write a Python script using `pathlib` to find duplicate files in a directory by SHA-256 hash.",
    "Write a `pytest` fixture that creates a temporary SQLite database and yields a connection.",
    "Write `pytest` parametrized unit tests for a `clamp(value, low, high)` function including edge cases.",
    "Write `pytest` tests using `monkeypatch` to test a function reading environment variables.",
    "Write `pytest` tests for an async FastAPI endpoint using `httpx.AsyncClient`.",
    "Write a `pytest` test suite for a `Stack` class checking push, pop, peek, and empty errors.",
    "Write a PostgreSQL query to find the top 3 highest-paid employees per department using `DENSE_RANK`.",
    "Write a PostgreSQL query to compute daily active users and 7-day rolling averages.",
    "Write a PostgreSQL query using `UPSERT` (`ON CONFLICT DO UPDATE`) to maintain user login counts.",
    "Write a SQL query to detect gaps in sequential integer invoice IDs.",
    "Write a SQL query joining `orders`, `order_items`, and `products` to calculate monthly revenue by category.",
    "Write a bash script with `set -euo pipefail` that backs up a directory into a timestamped tar.gz.",
    "Write a bash function that checks if required CLI commands exist and prints a clean error if missing.",
    "Write a clean multi-stage `Dockerfile` for a Python FastAPI app using `uv` and a non-root user.",
    "Write a Python function `diff_dicts(old, new)` returning added, removed, and changed keys.",
    "Implement Dijkstra's shortest path algorithm in Python using `heapq`.",
    "Write a Python function to compute Levenshtein edit distance between two strings using dynamic programming.",
    "Implement a Python `EventBus` class with `subscribe`, `unsubscribe`, and `publish`.",
    "Write a Python function `parse_csv_rows(text)` handling quoted commas using the `csv` module.",
    "Implement a Python `BoundedQueue` with thread-safe `put` and `get` using `threading.Condition`.",
    "Write a Python function to check balanced brackets `()[]{}` and return the index of the first mismatch.",
    "Implement a Python `PriorityTaskQueue` supporting task cancellation and stable FIFO tie-breaking.",
    "Write a Python function `redact_secrets(data)` that recursively masks keys matching password/token/key.",
    "Implement a Python `Version` class supporting semantic version parsing and comparison.",
    "Write a Python function `group_anagrams(words)` returning deterministic sorted groups.",
    "Implement a Python `RateWindow` class tracking p50, p95, and p99 latencies from a sliding list.",
    "Write a Python function `safe_json_loads(raw, default=None)` that handles decode errors cleanly.",
    "Write a Python function `transpose_matrix(grid)` that validates rectangular shape first.",
    "Implement a Python `BloomFilter` using `hashlib` and a `bytearray` bitset.",
    "Write a Python function to merge two sorted iterators lazily using `heapq.merge` or a generator.",
    "Implement a Python `ConsistentHashRing` with virtual nodes and `get_node(key)`.",
    "Explain the bug in a Python function using a mutable default list argument and show the fixed version.",
    "Explain why `is` should not be used to compare integers or strings in Python and show an example.",
    "Explain the difference between `asyncio.create_task` and `await` in Python with a short code example.",
    "Explain how Python's `dataclasses(frozen=True, slots=True)` improves memory and safety in 5 bullets.",
    "Explain how B-tree indexes speed up SQL range queries in 5 concise bullet points.",
    "Explain the difference between L1 and L2 regularization in machine learning in 5 crisp bullets.",
    "Explain how KV caching avoids recomputing past attention keys and values during LLM decoding.",
    "Explain why cosine learning rate decay with warmup stabilizes transformer training in 5 bullets.",
    "Fix a Python function that deletes items from a dict while iterating over it and explain the RuntimeError.",
    "Fix a Python binary search with an infinite loop bug when `mid = (lo + hi) // 2` and explain why.",
    "Write a Python function `canonical_json(obj)` that produces deterministic UTF-8 JSON bytes for hashing.",
    "Write a Python helper `atomic_write_text(path, content)` using a temp file and `os.replace`.",
]

VAL_PROMPTS: list[str] = [
    "Write a Python `Debounce` helper or `MovingAverage(window)` class with O(1) `next(val)` using `deque`.",
    "Write a FastAPI `GET /search` endpoint with query parameters `q`, `limit`, and `offset` validated by `Query`.",
    "Write a PostgreSQL query finding users who signed up in the last 14 days but have zero orders.",
    "Write a `pytest` test file for a `safe_divide(a, b)` function checking normal division and ZeroDivisionError.",
    "Write a Python function `invert_index(docs: dict[str, str]) -> dict[str, set[str]]` building a word index.",
    "Implement a Python `MinStack` supporting O(1) `push`, `pop`, `top`, and `get_min`.",
    "Explain how AdamW differs from standard Adam with L2 weight decay in 5 concise bullet points.",
    "Fix a Python off-by-one bug in a palindrome slice check and show the corrected function.",
]

# Exact same 8 unseen benchmark prompts from token_boost/prompts.py!
UNSEEN_BENCH_PROMPTS: list[dict[str, str]] = [
    {
        "id": "py_lru_ttl",
        "category": "python_algo",
        "user_prompt": (
            "Write a clean Python class `TTLCache` using `collections.OrderedDict` that "
            "supports `get(key, now)` and `put(key, value, ttl, now)` with capacity eviction "
            "that removes expired entries before evicting the least-recently-used live key. "
            "Include type hints and concise docstrings."
        ),
    },
    {
        "id": "py_token_bucket",
        "category": "python_algo",
        "user_prompt": (
            "Implement a thread-safe Python `TokenBucket` rate limiter class with `rate` "
            "(tokens per second), `capacity`, `allow(cost=1.0)`, and `wait_time(cost=1.0)` "
            "using `time.monotonic` and `threading.Lock`."
        ),
    },
    {
        "id": "fastapi_crud",
        "category": "backend_api",
        "user_prompt": (
            "Write a FastAPI router with Pydantic v2 models for managing background jobs: "
            "`POST /jobs`, `GET /jobs/{job_id}`, and `DELETE /jobs/{job_id}` using an "
            "in-memory dict store and proper 404/409 HTTPException responses."
        ),
    },
    {
        "id": "pytest_suite",
        "category": "unit_tests",
        "user_prompt": (
            "Write a concise `pytest` test file covering a `parse_duration(text: str) -> int` "
            "function that parses strings like '30s', '5m', '2h', '1h30m' into seconds and "
            "raises ValueError on negative, empty, or malformed inputs. Use `@pytest.mark.parametrize`."
        ),
    },
    {
        "id": "sql_window",
        "category": "sql_data",
        "user_prompt": (
            "Write a PostgreSQL query using CTEs and window functions to compute, for each "
            "customer_id, their total spend in the last 30 days, their rolling 3-order average "
            "amount, and their rank within their country by 30-day spend."
        ),
    },
    {
        "id": "json_schema_refactor",
        "category": "structured_io",
        "user_prompt": (
            "Write a Python function `normalize_events(records: list[dict]) -> list[dict]` "
            "that validates required keys ('id', 'ts', 'kind'), drops duplicates by 'id' "
            "keeping the newest 'ts', sorts by ('ts', 'id'), and returns clean dicts."
        ),
    },
    {
        "id": "bugfix_patch",
        "category": "debugging",
        "user_prompt": (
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
    },
    {
        "id": "explain_spec_decoding",
        "category": "technical_prose",
        "user_prompt": (
            "In 6 concise bullet points, explain why local LLM generation on Apple Silicon "
            "is memory-bandwidth bound during token generation and how speculative decoding "
            "preserves exact mathematical equivalence to the target model."
        ),
    },
]


def format_chatml(user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
# KV-cache utilities (compatible across transformers 4.x and 5.x)
# ---------------------------------------------------------------------------


def crop_kv_cache(past_key_values: Any, new_len: int) -> Any:
    """Truncate KV cache in-place (or return cropped copy) to `new_len` tokens.

    Avoids DynamicCache.crop() because transformers 5.x changed crop() to only accept
    negative relative counts, whereas slicing layer tensors works across 4.x and 5.x.
    """
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[:, :, :new_len, :]
                layer.values = layer.values[:, :, :new_len, :]
        return past_key_values
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for i in range(len(past_key_values.key_cache)):
            past_key_values.key_cache[i] = past_key_values.key_cache[i][:, :, :new_len, :]
            past_key_values.value_cache[i] = past_key_values.value_cache[i][:, :, :new_len, :]
        if hasattr(past_key_values, "_seen_tokens"):
            past_key_values._seen_tokens = new_len
        return past_key_values
    # Legacy tuple of (k, v)
    return tuple((k[:, :, :new_len, :], v[:, :, :new_len, :]) for k, v in past_key_values)


def gather_and_crop_kv_cache(
    past_key_values: Any,
    past_len: int,
    accepted_rel_indices: list[int],
) -> Any:
    """For tree verification: copy accepted tree-node KV entries right after `past_len` and crop."""
    abs_indices = [past_len + idx for idx in accepted_rel_indices]
    new_len = past_len + len(abs_indices)

    def _compact(t: torch.Tensor) -> torch.Tensor:
        idx_t = torch.tensor(abs_indices, device=t.device, dtype=torch.long)
        selected = t.index_select(dim=2, index=idx_t)
        t[:, :, past_len:new_len, :] = selected
        return t[:, :, :new_len, :]

    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = _compact(layer.keys)
                layer.values = _compact(layer.values)
        return past_key_values
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for i in range(len(past_key_values.key_cache)):
            past_key_values.key_cache[i] = _compact(past_key_values.key_cache[i])
            past_key_values.value_cache[i] = _compact(past_key_values.value_cache[i])
        if hasattr(past_key_values, "_seen_tokens"):
            past_key_values._seen_tokens = new_len
        return past_key_values
    return tuple((_compact(k), _compact(v)) for k, v in past_key_values)


# ---------------------------------------------------------------------------
# Medusa Multi-Token Prediction Heads (lightweight ResBlock + shared lm_head)
# ---------------------------------------------------------------------------


class MedusaResBlock(nn.Module):
    """Canonical Medusa residual block: x + SiLU(Linear(x))."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.linear(x))


class MedusaHeads(nn.Module):
    """K parallel multi-token prediction heads sharing the frozen target lm_head.

    Head k (0-indexed) maps the frozen base model's final hidden state h_t
    into a transformed hidden vector projected by the frozen lm_head to predict
    token t + k + 2 (since the base lm_head already predicts t + 1).
    """

    def __init__(self, hidden_size: int, num_heads: int = 3, num_layers: int = 2) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    *[MedusaResBlock(hidden_size) for _ in range(num_layers)],
                    nn.LayerNorm(hidden_size),
                )
                for _ in range(num_heads)
            ]
        )

    def forward_hidden(self, h: torch.Tensor) -> list[torch.Tensor]:
        return [head(h) for head in self.heads]

    def forward_logits(self, h: torch.Tensor, lm_head: nn.Module) -> list[torch.Tensor]:
        return [lm_head(head(h).to(lm_head.weight.dtype)) for head in self.heads]


# ---------------------------------------------------------------------------
# Decoding Algorithms (Baseline, Medusa Chain, Medusa Tree, Speculative Draft)
# ---------------------------------------------------------------------------


@torch.no_grad()
def decode_baseline_greedy(
    model: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
) -> dict[str, Any]:
    """Standard 1-token-at-a-time greedy decoding with KV cache."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model(input_ids=input_ids, use_cache=True)
    past_kv = out.past_key_values
    next_tok = int(out.logits[0, -1].argmax().item())
    generated = [next_tok]
    forward_calls = 1

    while len(generated) < max_new_tokens and next_tok != eos_token_id:
        step_in = torch.tensor([[next_tok]], device=input_ids.device, dtype=torch.long)
        out = model(input_ids=step_in, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax().item())
        generated.append(next_tok)
        forward_calls += 1

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "tokens": generated,
        "num_tokens": len(generated),
        "forward_calls": forward_calls,
        "tokens_per_step": len(generated) / max(forward_calls, 1),
        "elapsed_s": elapsed,
        "tok_s": len(generated) / max(elapsed, 1e-6),
    }


@torch.no_grad()
def decode_medusa_chain(
    model: Any,
    medusa: MedusaHeads,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
) -> dict[str, Any]:
    """Exact greedy Medusa chain decoding: verify [t+1, h0, h1, h2] in 1 forward pass."""
    device = input_ids.device
    k_heads = medusa.num_heads
    lm_head = model.lm_head

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
    past_kv = out.past_key_values
    past_len = input_ids.shape[1]
    t1 = int(out.logits[0, -1].argmax().item())
    last_h = out.hidden_states[-1][:, -1:, :]  # [1, 1, H]

    generated: list[int] = []
    forward_calls = 1
    draft_steps = 0
    total_accepted_drafts = 0
    per_head_hits = [0] * k_heads

    while len(generated) < max_new_tokens:
        if t1 == eos_token_id:
            generated.append(t1)
            break

        # Predict k_heads draft tokens from frozen hidden state
        medusa_logits = medusa.forward_logits(last_h.float(), lm_head)
        drafts = [int(lg[0, 0].argmax().item()) for lg in medusa_logits]
        cand = [t1, *drafts]  # length = 1 + k_heads

        step_in = torch.tensor([cand], device=device, dtype=torch.long)
        out = model(
            input_ids=step_in,
            past_key_values=past_kv,
            use_cache=True,
            output_hidden_states=True,
        )
        past_kv = out.past_key_values
        forward_calls += 1
        draft_steps += 1

        step_preds = out.logits[0].argmax(dim=-1).tolist()  # length = 1 + k_heads
        n_accept = 0
        for i in range(k_heads):
            if drafts[i] == step_preds[i]:
                n_accept += 1
                per_head_hits[i] += 1
            else:
                break

        total_accepted_drafts += n_accept
        emitted = cand[: 1 + n_accept]

        # Stop cleanly if EOS occurred inside emitted tokens
        hit_eos = False
        for tok in emitted:
            generated.append(tok)
            if tok == eos_token_id or len(generated) >= max_new_tokens:
                hit_eos = True
                break
        if hit_eos:
            break

        past_len += 1 + n_accept
        past_kv = crop_kv_cache(past_kv, past_len)
        t1 = step_preds[n_accept]
        last_h = out.hidden_states[-1][:, n_accept : n_accept + 1, :]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "tokens": generated,
        "num_tokens": len(generated),
        "forward_calls": forward_calls,
        "draft_steps": draft_steps,
        "tokens_per_step": len(generated) / max(draft_steps, 1),
        "draft_accept_rate": total_accepted_drafts / max(draft_steps * k_heads, 1),
        "per_head_accept_rate": [h / max(draft_steps, 1) for h in per_head_hits],
        "elapsed_s": elapsed,
        "tok_s": len(generated) / max(elapsed, 1e-6),
    }


def build_medusa_tree_spec() -> tuple[list[tuple[int, ...]], list[int], list[int], list[list[int]]]:
    """Compact 13-node Medusa tree over 3 heads.

    Returns:
        paths: tuple of (head_rank_0, ...) for each node (root is ())
        parents: parent node index (-1 for root)
        depths: depth of each node (0..3)
        children: list of child node indices for each node
    """
    paths: list[tuple[int, ...]] = [
        (),            # 0: root (t1)
        (0,),          # 1: h0 top-1
        (1,),          # 2: h0 top-2
        (2,),          # 3: h0 top-3
        (0, 0),        # 4: h0[0] -> h1[0]
        (0, 1),        # 5: h0[0] -> h1[1]
        (0, 2),        # 6: h0[0] -> h1[2]
        (1, 0),        # 7: h0[1] -> h1[0]
        (1, 1),        # 8: h0[1] -> h1[1]
        (0, 0, 0),     # 9: h0[0] -> h1[0] -> h2[0]
        (0, 0, 1),     # 10: h0[0] -> h1[0] -> h2[1]
        (0, 1, 0),     # 11: h0[0] -> h1[1] -> h2[0]
        (1, 0, 0),     # 12: h0[1] -> h1[0] -> h2[0]
    ]
    path_to_idx = {p: i for i, p in enumerate(paths)}
    parents = [-1 if len(p) == 0 else path_to_idx[p[:-1]] for p in paths]
    depths = [len(p) for p in paths]
    children: list[list[int]] = [[] for _ in paths]
    for idx, par in enumerate(parents):
        if par >= 0:
            children[par].append(idx)
    return paths, parents, depths, children


def build_tree_ancestor_matrix(parents: list[int]) -> torch.Tensor:
    """Boolean [N, N] matrix where M[i, j] is True iff node j is an ancestor of (or equal to) node i."""
    n = len(parents)
    m = torch.zeros((n, n), dtype=torch.bool)
    for i in range(n):
        curr = i
        while curr >= 0:
            m[i, curr] = True
            curr = parents[curr]
    return m


@torch.no_grad()
def decode_medusa_tree(
    model: Any,
    medusa: MedusaHeads,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
) -> dict[str, Any]:
    """Exact greedy Medusa tree verification with custom 4D causal tree attention mask."""
    device = input_ids.device
    dtype = next(model.parameters()).dtype
    min_val = torch.finfo(dtype).min
    lm_head = model.lm_head

    paths, parents, depths, children = build_medusa_tree_spec()
    tree_size = len(paths)
    ancestor_bool = build_tree_ancestor_matrix(parents).to(device)
    depths_t = torch.tensor(depths, device=device, dtype=torch.long).unsqueeze(0)  # [1, N]

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
    past_kv = out.past_key_values
    past_len = input_ids.shape[1]
    t1 = int(out.logits[0, -1].argmax().item())
    last_h = out.hidden_states[-1][:, -1:, :]

    generated: list[int] = []
    forward_calls = 1
    draft_steps = 0
    total_accepted_drafts = 0

    while len(generated) < max_new_tokens:
        if t1 == eos_token_id:
            generated.append(t1)
            break

        medusa_logits = medusa.forward_logits(last_h.float(), lm_head)
        top_ids = [
            torch.topk(lg[0, 0], k=3).indices.tolist() for lg in medusa_logits
        ]  # 3 heads x top-3

        tree_tokens = [t1]
        for p in paths[1:]:
            head_idx = len(p) - 1
            rank = p[-1]
            tree_tokens.append(top_ids[head_idx][rank])

        step_in = torch.tensor([tree_tokens], device=device, dtype=torch.long)
        pos_ids = past_len + depths_t  # [1, tree_size]

        # Build 4D additive mask: [1, 1, tree_size, past_len + tree_size]
        attn_mask = torch.zeros(
            (1, 1, tree_size, past_len + tree_size), device=device, dtype=dtype
        )
        tree_block = torch.where(
            ancestor_bool,
            torch.zeros((tree_size, tree_size), device=device, dtype=dtype),
            torch.full((tree_size, tree_size), min_val, device=device, dtype=dtype),
        )
        attn_mask[0, 0, :, past_len:] = tree_block

        out = model(
            input_ids=step_in,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            past_key_values=past_kv,
            use_cache=True,
            output_hidden_states=True,
        )
        past_kv = out.past_key_values
        forward_calls += 1
        draft_steps += 1

        step_preds = out.logits[0].argmax(dim=-1).tolist()
        curr_node = 0
        accepted_nodes = [0]
        emitted = [tree_tokens[0]]

        while True:
            target_next = step_preds[curr_node]
            matched_child = None
            for ch in children[curr_node]:
                if tree_tokens[ch] == target_next:
                    matched_child = ch
                    break
            if matched_child is None:
                break
            curr_node = matched_child
            accepted_nodes.append(curr_node)
            emitted.append(tree_tokens[curr_node])

        total_accepted_drafts += len(accepted_nodes) - 1

        hit_eos = False
        for tok in emitted:
            generated.append(tok)
            if tok == eos_token_id or len(generated) >= max_new_tokens:
                hit_eos = True
                break
        if hit_eos:
            break

        past_kv = gather_and_crop_kv_cache(past_kv, past_len, accepted_nodes)
        past_len += len(accepted_nodes)
        last_node = accepted_nodes[-1]
        t1 = step_preds[last_node]
        last_h = out.hidden_states[-1][:, last_node : last_node + 1, :]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "tokens": generated,
        "num_tokens": len(generated),
        "forward_calls": forward_calls,
        "draft_steps": draft_steps,
        "tokens_per_step": len(generated) / max(draft_steps, 1),
        "avg_accepted_drafts": total_accepted_drafts / max(draft_steps, 1),
        "elapsed_s": elapsed,
        "tok_s": len(generated) / max(elapsed, 1e-6),
    }


@torch.no_grad()
def decode_speculative_draft(
    target_model: Any,
    draft_model: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    gamma: int = 4,
) -> dict[str, Any]:
    """Exact greedy speculative decoding using a separate tiny draft model (same PyTorch runtime)."""
    device = input_ids.device

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Prefill both models
    t_out = target_model(input_ids=input_ids, use_cache=True)
    t_kv = t_out.past_key_values
    t_len = input_ids.shape[1]
    t1 = int(t_out.logits[0, -1].argmax().item())

    d_out = draft_model(input_ids=input_ids, use_cache=True)
    d_kv = d_out.past_key_values
    d_len = input_ids.shape[1]

    generated: list[int] = []
    target_calls = 1
    draft_steps = 0
    total_drafted = 0
    total_accepted = 0

    while len(generated) < max_new_tokens:
        if t1 == eos_token_id:
            generated.append(t1)
            break

        # Draft gamma tokens starting from guaranteed token t1
        drafts: list[int] = []
        curr_d_tok = t1
        for _ in range(gamma):
            d_in = torch.tensor([[curr_d_tok]], device=device, dtype=torch.long)
            d_out = draft_model(input_ids=d_in, past_key_values=d_kv, use_cache=True)
            d_kv = d_out.past_key_values
            d_next = int(d_out.logits[0, -1].argmax().item())
            drafts.append(d_next)
            curr_d_tok = d_next
            if d_next == eos_token_id:
                break

        cand = [t1, *drafts]
        step_in = torch.tensor([cand], device=device, dtype=torch.long)
        t_out = target_model(input_ids=step_in, past_key_values=t_kv, use_cache=True)
        t_kv = t_out.past_key_values
        target_calls += 1
        draft_steps += 1
        total_drafted += len(drafts)

        step_preds = t_out.logits[0].argmax(dim=-1).tolist()
        n_accept = 0
        for i, d_tok in enumerate(drafts):
            if d_tok == step_preds[i]:
                n_accept += 1
            else:
                break

        total_accepted += n_accept
        emitted = cand[: 1 + n_accept]

        hit_eos = False
        for tok in emitted:
            generated.append(tok)
            if tok == eos_token_id or len(generated) >= max_new_tokens:
                hit_eos = True
                break
        if hit_eos:
            break

        # Advance both KV caches to exact committed prefix (t_len + 1 + n_accept)
        t_len += 1 + n_accept
        t_kv = crop_kv_cache(t_kv, t_len)
        # Note: draft model saw `t1` + first `len(drafts)-1` tokens during drafting (length d_len + len(drafts)),
        # and if all `len(drafts)` were accepted, draft KV hasn't seen the final accepted draft token yet!
        d_kv_curr_len = d_len + len(drafts)
        if n_accept < len(drafts):
            # Draft already processed t1 and drafts[:n_accept]; crop right to t_len
            d_kv = crop_kv_cache(d_kv, t_len)
        else:
            # Draft processed t1 and drafts[:-1] (length d_len + len(drafts)); feed final accepted draft token
            last_acc_in = torch.tensor([[drafts[-1]]], device=device, dtype=torch.long)
            d_out = draft_model(input_ids=last_acc_in, past_key_values=d_kv, use_cache=True)
            d_kv = d_out.past_key_values
        d_len = t_len

        t1 = step_preds[n_accept]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "tokens": generated,
        "num_tokens": len(generated),
        "forward_calls": target_calls,
        "draft_steps": draft_steps,
        "tokens_per_step": len(generated) / max(draft_steps, 1),
        "draft_accept_rate": total_accepted / max(total_drafted, 1),
        "elapsed_s": elapsed,
        "tok_s": len(generated) / max(elapsed, 1e-6),
    }


# ---------------------------------------------------------------------------
# Self-distillation data collection + Medusa head training
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_self_distilled_sequences(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 192,
    batch_size: int = 8,
) -> list[tuple[list[int], int]]:
    """Generate exact target completions in batches; return (full_token_ids, prompt_len)."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    results: list[tuple[list[int], int]] = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = [format_chatml(p) for p in prompts[start : start + batch_size]]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(model.device)
        prompt_padded_len = enc.input_ids.shape[1]

        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for i in range(len(batch_prompts)):
            attn_mask = enc.attention_mask[i]
            real_prompt_len = int(attn_mask.sum().item())
            pad_offset = prompt_padded_len - real_prompt_len
            seq = gen_ids[i, pad_offset:].tolist()
            # Trim trailing pad/eos duplicates after first eos in assistant part
            asst = seq[real_prompt_len:]
            if tokenizer.eos_token_id in asst:
                eos_idx = asst.index(tokenizer.eos_token_id)
                asst = asst[: eos_idx + 1]
            full_seq = seq[:real_prompt_len] + asst
            if len(asst) >= 8:
                results.append((full_seq, real_prompt_len))

        log(
            f"Self-distilled {min(start + batch_size, len(prompts))}/{len(prompts)} prompts "
            f"(kept {len(results)})"
        )
    return results


@torch.no_grad()
def extract_hidden_dataset(
    model: Any,
    sequences: list[tuple[list[int], int]],
    num_heads: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen final hidden states H and future token targets [t+2..t+1+K] on assistant spans."""
    all_h: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for seq, prompt_len in sequences:
        if len(seq) <= prompt_len + num_heads + 1:
            continue
        ids = torch.tensor([seq], device=model.device, dtype=torch.long)
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[-1][0]  # [L, H] in fp16

        # Position p (starting at prompt_len - 1, which predicts first assistant token at p+1)
        # needs future tokens at p+2, p+3, ..., p+1+num_heads
        start_p = prompt_len - 1
        end_p = len(seq) - (num_heads + 1)
        if end_p <= start_p:
            continue

        all_h.append(h[start_p:end_p].cpu())
        tgt = torch.stack(
            [
                torch.tensor(seq[start_p + k + 2 : end_p + k + 2], dtype=torch.long)
                for k in range(num_heads)
            ],
            dim=-1,
        )  # [N, num_heads]
        all_targets.append(tgt)

    return torch.cat(all_h, dim=0), torch.cat(all_targets, dim=0)


def eval_medusa_accuracy(
    medusa: MedusaHeads,
    lm_head: nn.Module,
    val_h: torch.Tensor,
    val_y: torch.Tensor,
    batch_size: int = 256,
) -> dict[str, Any]:
    medusa.eval()
    device = lm_head.weight.device
    num_heads = medusa.num_heads
    top1 = [0] * num_heads
    top5 = [0] * num_heads
    total = val_h.shape[0]
    total_loss = 0.0

    with torch.no_grad():
        for start in range(0, total, batch_size):
            bh = val_h[start : start + batch_size].to(device, dtype=torch.float32)
            by = val_y[start : start + batch_size].to(device)
            logits_list = medusa.forward_logits(bh, lm_head)
            for k, lg in enumerate(logits_list):
                lg_f = lg.float()
                total_loss += F.cross_entropy(lg_f, by[:, k], reduction="sum").item()
                top1[k] += (lg_f.argmax(dim=-1) == by[:, k]).sum().item()
                top5_idx = lg_f.topk(5, dim=-1).indices
                top5[k] += (top5_idx == by[:, k].unsqueeze(-1)).any(dim=-1).sum().item()

    return {
        "val_loss": total_loss / max(total * num_heads, 1),
        "top1": [round(c / max(total, 1), 4) for c in top1],
        "top5": [round(c / max(total, 1), 4) for c in top5],
    }


def train_medusa_heads(
    medusa: MedusaHeads,
    lm_head: nn.Module,
    train_h: torch.Tensor,
    train_y: torch.Tensor,
    val_h: torch.Tensor,
    val_y: torch.Tensor,
    *,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> list[dict[str, Any]]:
    device = lm_head.weight.device
    medusa.to(device)
    optimizer = torch.optim.AdamW(medusa.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(train_h.shape[0] / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    head_weights = [0.8**k for k in range(medusa.num_heads)]

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state = None
    n = train_h.shape[0]

    for epoch in range(1, epochs + 1):
        medusa.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        batches = 0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bh = train_h[idx].to(device, dtype=torch.float32)
            by = train_y[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits_list = medusa.forward_logits(bh, lm_head)
            loss = sum(
                head_weights[k] * F.cross_entropy(logits_list[k].float(), by[:, k])
                for k in range(medusa.num_heads)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(medusa.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            batches += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            val_metrics = eval_medusa_accuracy(medusa, lm_head, val_h, val_y)
            rec = {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(batches, 1), 4),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in val_metrics.items()},
            }
            history.append(rec)
            log(
                f"Epoch {epoch:02d}/{epochs} | train_loss={rec['train_loss']:.3f} "
                f"| val_loss={rec['val_loss']:.3f} | top1={rec['top1']} | top5={rec['top5']}"
            )
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in medusa.state_dict().items()}

    if best_state is not None:
        medusa.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return history


def compare_token_lists(ref: list[int], cand: list[int]) -> dict[str, Any]:
    same_len = min(len(ref), len(cand))
    prefix_match = 0
    for a, b in zip(ref, cand):
        if a == b:
            prefix_match += 1
        else:
            break
    exact_elem = sum(1 for a, b in zip(ref, cand) if a == b)
    return {
        "exact_full_match": ref == cand,
        "prefix_match_ratio": round(prefix_match / max(len(ref), 1), 4),
        "token_match_ratio": round(exact_elem / max(max(len(ref), len(cand)), 1), 4),
        "ref_len": len(ref),
        "cand_len": len(cand),
    }


def main() -> int:
    wall_t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required for Colab T4 benchmark."
    gpu_name = torch.cuda.get_device_name(0)
    log(f"Running on GPU: {gpu_name} (torch {torch.__version__})")

    target_id = os.environ.get("TARGET_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    draft_id = os.environ.get("DRAFT_MODEL", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
    max_new_bench = int(os.environ.get("BENCH_MAX_NEW_TOKENS", "160"))
    medusa_epochs = int(os.environ.get("MEDUSA_EPOCHS", "30"))

    log(f"Loading frozen target model: {target_id} (float32 on T4 to prevent Qwen2.5 fp16 overflow & ensure exact greedy match)")
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    target_model = AutoModelForCausalLM.from_pretrained(
        target_id,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda")
    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    hidden_size = int(target_model.config.hidden_size)
    eos_id = int(tokenizer.eos_token_id)
    log(f"Target loaded: hidden_size={hidden_size}, vocab={target_model.config.vocab_size}")

    # Immediate preflight sanity check BEFORE generating data
    warm_ids = tokenizer(format_chatml("Print hello world in Python."), return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        w_out = target_model(input_ids=warm_ids, use_cache=True, output_hidden_states=True)
        assert not torch.isnan(w_out.logits).any(), "NaN detected in target model logits!"
        assert not torch.isinf(w_out.logits).any(), "Inf detected in target model logits!"
        h_diff = (target_model.lm_head(w_out.hidden_states[-1]) - w_out.logits).abs().max().item()
        log(f"Sanity check |lm_head(hidden_states[-1]) - logits|_max = {h_diff:.6f}")
        assert h_diff < 1e-2, f"Expected post-norm hidden_states[-1], got diff={h_diff}"
        kv_test = crop_kv_cache(w_out.past_key_values, 5)
        if hasattr(kv_test, "get_seq_length"):
            assert kv_test.get_seq_length() == 5, f"KV crop failed: got {kv_test.get_seq_length()}"
    del w_out, kv_test
    torch.cuda.empty_cache()

    # Phase 1: Self-distillation data generation from frozen target
    t_gen0 = time.perf_counter()
    log(f"Phase 1: Generating self-distilled completions ({len(TRAIN_PROMPTS)} train, {len(VAL_PROMPTS)} val)...")
    train_seqs = generate_self_distilled_sequences(
        target_model, tokenizer, TRAIN_PROMPTS, max_new_tokens=160, batch_size=4
    )
    val_seqs = generate_self_distilled_sequences(
        target_model, tokenizer, VAL_PROMPTS, max_new_tokens=160, batch_size=4
    )
    gen_seconds = time.perf_counter() - t_gen0
    sample_text = tokenizer.decode(train_seqs[0][0][train_seqs[0][1]:], skip_special_tokens=True)
    log(f"Sample self-distilled output[0] ({len(sample_text)} chars): {sample_text[:140]!r}")

    log("Extracting frozen final hidden states...")
    train_h, train_y = extract_hidden_dataset(target_model, train_seqs, num_heads=3)
    val_h, val_y = extract_hidden_dataset(target_model, val_seqs, num_heads=3)
    n_train_tokens = int(train_h.shape[0])
    n_val_tokens = int(val_h.shape[0])
    log(
        f"Cached hidden dataset: train={n_train_tokens} tokens ({train_h.nbytes / 1e6:.1f} MB), "
        f"val={n_val_tokens} tokens"
    )

    # Phase 2: Benchmark Baseline + Untrained Medusa first (sanity floor)
    medusa = MedusaHeads(hidden_size=hidden_size, num_heads=3, num_layers=2).to("cuda")
    medusa_params = sum(p.numel() for p in medusa.parameters())
    medusa_fp16_mb = medusa_params * 2 / (1024 * 1024)
    log(f"Medusa heads: {medusa_params:,} params ({medusa_fp16_mb:.2f} MB in fp16)")

    untrained_eval = eval_medusa_accuracy(medusa, target_model.lm_head, val_h, val_y)
    log(f"Untrained Medusa val accuracy: top1={untrained_eval['top1']} top5={untrained_eval['top5']}")

    # Warmup CUDA kernels + verify chain & tree exactness on short prompt
    wb = decode_baseline_greedy(target_model, warm_ids, 24, eos_id)
    wc = decode_medusa_chain(target_model, medusa, warm_ids, 24, eos_id)
    wt = decode_medusa_tree(target_model, medusa, warm_ids, 24, eos_id)
    log(
        f"Warmup exactness: chain_match={compare_token_lists(wb['tokens'], wc['tokens'])['token_match_ratio']*100:.1f}% "
        f"tree_match={compare_token_lists(wb['tokens'], wt['tokens'])['token_match_ratio']*100:.1f}%"
    )

    log(f"Benchmarking Baseline & Untrained Medusa on {len(UNSEEN_BENCH_PROMPTS)} unseen prompts...")
    baseline_runs: list[dict[str, Any]] = []
    untrained_chain_runs: list[dict[str, Any]] = []
    for item in UNSEEN_BENCH_PROMPTS:
        ids = tokenizer(format_chatml(item["user_prompt"]), return_tensors="pt").input_ids.to("cuda")
        b = decode_baseline_greedy(target_model, ids, max_new_bench, eos_id)
        u = decode_medusa_chain(target_model, medusa, ids, max_new_bench, eos_id)
        b["id"] = item["id"]
        b["category"] = item["category"]
        u["id"] = item["id"]
        u["match"] = compare_token_lists(b["tokens"], u["tokens"])
        baseline_runs.append(b)
        untrained_chain_runs.append(u)

    # Phase 3: Train Medusa heads on cached hidden states
    t_train0 = time.perf_counter()
    log(f"Phase 3: Training 3 Medusa heads for {medusa_epochs} epochs on cached hidden states...")
    train_history = train_medusa_heads(
        medusa,
        target_model.lm_head,
        train_h,
        train_y,
        val_h,
        val_y,
        epochs=medusa_epochs,
        batch_size=256,
        lr=2e-3,
    )
    train_seconds = time.perf_counter() - t_train0
    trained_eval = eval_medusa_accuracy(medusa, target_model.lm_head, val_h, val_y)
    log(
        f"Trained Medusa complete in {train_seconds:.1f}s | "
        f"top1={trained_eval['top1']} top5={trained_eval['top5']}"
    )

    # Phase 4: Benchmark Trained Medusa Chain & Tree on the 8 unseen prompts
    log("Phase 4: Benchmarking Trained Medusa (Chain & 13-node Tree) on 8 unseen prompts...")
    medusa.eval()
    medusa_chain_runs: list[dict[str, Any]] = []
    medusa_tree_runs: list[dict[str, Any]] = []
    for item, b in zip(UNSEEN_BENCH_PROMPTS, baseline_runs):
        ids = tokenizer(format_chatml(item["user_prompt"]), return_tensors="pt").input_ids.to("cuda")
        c = decode_medusa_chain(target_model, medusa, ids, max_new_bench, eos_id)
        t = decode_medusa_tree(target_model, medusa, ids, max_new_bench, eos_id)
        c["id"] = item["id"]
        c["category"] = item["category"]
        c["match"] = compare_token_lists(b["tokens"], c["tokens"])
        t["id"] = item["id"]
        t["category"] = item["category"]
        t["match"] = compare_token_lists(b["tokens"], t["tokens"])
        medusa_chain_runs.append(c)
        medusa_tree_runs.append(t)
        log(
            f"  {item['id']:22s} | base={b['tok_s']:5.1f} tok/s "
            f"| chain={c['tok_s']:5.1f} tok/s ({c['tokens_per_step']:.2f} tok/step, match={c['match']['token_match_ratio']*100:.1f}%) "
            f"| tree={t['tok_s']:5.1f} tok/s ({t['tokens_per_step']:.2f} tok/step, match={t['match']['token_match_ratio']*100:.1f}%)"
        )

    # Free Medusa & cached tensors before loading 0.5B draft model in float32
    medusa.to("cpu")
    del train_h, train_y, val_h, val_y
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 5: Same-GPU Speculative Draft comparison (Qwen2.5-Coder-0.5B-Instruct)
    log(f"Phase 5: Loading off-the-shelf draft model {draft_id} (float32) for same-GPU head-to-head comparison...")
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_id,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda")
    draft_model.eval()
    draft_params = sum(p.numel() for p in draft_model.parameters())
    draft_fp16_mb = draft_params * 2 / (1024 * 1024)
    log(f"Draft model loaded: {draft_params:,} params ({draft_fp16_mb:.1f} MB in fp16)")

    # Warmup draft speculative
    _ = decode_speculative_draft(target_model, draft_model, warm_ids, 24, eos_id, gamma=4)

    draft_runs: list[dict[str, Any]] = []
    for item, b in zip(UNSEEN_BENCH_PROMPTS, baseline_runs):
        ids = tokenizer(format_chatml(item["user_prompt"]), return_tensors="pt").input_ids.to("cuda")
        d = decode_speculative_draft(target_model, draft_model, ids, max_new_bench, eos_id, gamma=4)
        d["id"] = item["id"]
        d["category"] = item["category"]
        d["match"] = compare_token_lists(b["tokens"], d["tokens"])
        draft_runs.append(d)
        log(
            f"  {item['id']:22s} | draft-0.5B={d['tok_s']:5.1f} tok/s "
            f"({d['tokens_per_step']:.2f} tok/step, acc={d['draft_accept_rate']*100:.1f}%, "
            f"match={d['match']['token_match_ratio']*100:.1f}%)"
        )

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    wall_seconds = time.perf_counter() - wall_t0

    def summarize(runs: list[dict[str, Any]], base_runs: list[dict[str, Any]]) -> dict[str, Any]:
        tot_tok = sum(r["num_tokens"] for r in runs)
        tot_sec = sum(r["elapsed_s"] for r in runs)
        base_tok = sum(r["num_tokens"] for r in base_runs)
        base_sec = sum(r["elapsed_s"] for r in base_runs)
        agg_tok_s = tot_tok / max(tot_sec, 1e-6)
        base_tok_s = base_tok / max(base_sec, 1e-6)
        avg_tps = sum(r["tokens_per_step"] for r in runs) / len(runs)
        exact_full = sum(1 for r in runs if r.get("match", {}).get("exact_full_match", True))
        avg_tok_match = sum(r.get("match", {}).get("token_match_ratio", 1.0) for r in runs) / len(runs)
        return {
            "agg_tok_s": round(agg_tok_s, 2),
            "speedup_vs_base": round(agg_tok_s / max(base_tok_s, 1e-6), 3),
            "mean_tokens_per_step": round(avg_tps, 3),
            "exact_full_matches": f"{exact_full}/{len(runs)}",
            "mean_token_match_ratio": round(avg_tok_match, 4),
        }

    # Strip raw token lists before serializing compact JSON
    def strip_tokens(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if k != "tokens"} for r in runs]

    report = {
        "gpu_name": gpu_name,
        "target_model": target_id,
        "draft_model": draft_id,
        "max_new_tokens": max_new_bench,
        "train_tokens": n_train_tokens,
        "val_tokens": n_val_tokens,
        "medusa_params": medusa_params,
        "medusa_fp16_mb": round(medusa_fp16_mb, 2),
        "draft_params": draft_params,
        "draft_fp16_mb": round(draft_fp16_mb, 1),
        "gen_seconds": round(gen_seconds, 1),
        "train_seconds": round(train_seconds, 1),
        "wall_seconds": round(wall_seconds, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "untrained_val_eval": untrained_eval,
        "trained_val_eval": trained_eval,
        "train_history": train_history,
        "summary": {
            "baseline": summarize(baseline_runs, baseline_runs),
            "untrained_medusa_chain": summarize(untrained_chain_runs, baseline_runs),
            "trained_medusa_chain": summarize(medusa_chain_runs, baseline_runs),
            "trained_medusa_tree": summarize(medusa_tree_runs, baseline_runs),
            "spec_draft_0_5b_gamma4": summarize(draft_runs, baseline_runs),
        },
        "per_prompt": {
            "baseline": strip_tokens(baseline_runs),
            "trained_medusa_chain": strip_tokens(medusa_chain_runs),
            "trained_medusa_tree": strip_tokens(medusa_tree_runs),
            "spec_draft_0_5b_gamma4": strip_tokens(draft_runs),
        },
    }

    out_path = Path("/content/medusa_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"Saved full report to {out_path}")
    print("MEDUSA_SUMMARY_JSON_START", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("MEDUSA_SUMMARY_JSON_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
