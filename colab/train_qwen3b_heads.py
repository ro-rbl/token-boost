#!/usr/bin/env python3
"""Colab T4 Trainer: Self-distill Qwen2.5-3B-Instruct (~130k-160k tokens) and train BOTH:
  1. Standard Medusa Multi-Token Heads (4 parallel heads, ~64 MB fp16)
  2. Hydra Token-Conditioned Multi-Token Heads (4 sequential bottleneck MLP heads, ~48 MB fp16)

Both architectures share the target model's frozen `embed_tokens` / `lm_head`, require
ZERO transformer attention layers, and export clean fp16 `.safetensors` weights compatible
with our native Apple Silicon MLX inference engine (`mlx-community/Qwen2.5-3B-Instruct-4bit`).
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[train3b {ts} UTC] {msg}", flush=True)


def ensure_deps() -> None:
    needed = []
    for pkg, mod in [
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("safetensors", "safetensors"),
    ]:
        if importlib.util.find_spec(mod) is None:
            needed.append(pkg)
    if needed:
        log(f"Installing missing packages: {needed}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])


ensure_deps()

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("TOKEN_BOOST_MODEL", "Qwen/Qwen2.5-3B-Instruct")
OUT_DIR = Path(os.environ.get("TOKEN_BOOST_OUT_DIR", "/content/token_boost_out"))
NUM_HEADS = int(os.environ.get("TOKEN_BOOST_NUM_HEADS", "4"))
NUM_CODE_PROMPTS = int(os.environ.get("TOKEN_BOOST_CODE_PROMPTS", "300"))
NUM_GENERAL_PROMPTS = int(os.environ.get("TOKEN_BOOST_GENERAL_PROMPTS", "300"))
MAX_NEW_TOKENS = int(os.environ.get("TOKEN_BOOST_MAX_NEW_TOKENS", "224"))
GEN_BATCH_SIZE = int(os.environ.get("TOKEN_BOOST_GEN_BATCH", "16"))
EPOCHS = int(os.environ.get("TOKEN_BOOST_EPOCHS", "14"))
SEED = 42

SYSTEM_PROMPT = "You are a helpful, concise assistant."

# Built-in fallback engineering prompts (completely disjoint from held-out eval suite)
CURATED_PROMPTS: list[str] = [
    "Write a Python function `chunk_list(items, size)` that yields fixed-size chunks with type hints.",
    "Implement a Python `retry(max_attempts, delay)` decorator with exponential backoff.",
    "Write a Python function to flatten arbitrarily nested lists and tuples without recursion.",
    "Implement an in-memory `RingBuffer` class in Python with `append`, `pop`, and `is_full`.",
    "Write a Python function `deep_merge(a, b)` that recursively merges two dicts without mutating inputs.",
    "Implement binary search `lower_bound(nums, target)` and `upper_bound(nums, target)` in Python.",
    "Write a Python context manager `Timer` that records elapsed wall-clock time using `time.perf_counter`.",
    "Implement a Python `Trie` class with `insert`, `search`, and `starts_with` methods.",
    "Write a Python function to parse simple INI config text into a nested dictionary.",
    "Implement a Python `SlidingWindowCounter` for counting events over the last N seconds.",
    "Write a Python function `top_k_frequent(words, k)` using `collections.Counter` and `heapq`.",
    "Implement a Python `UnionFind` data structure with path compression and union by rank.",
    "Write a Python async helper `gather_with_concurrency(limit, *coros)` using `asyncio.Semaphore`.",
    "Write a Python function to validate an IPv4 address string without using the `ipaddress` module.",
    "Implement topological sort using Kahn's algorithm in Python and raise ValueError on cycles.",
    "Write a Python dataclass `Pagination` that computes total_pages, has_next, and offset.",
    "Implement a Python generator `read_jsonl(path)` that skips blank lines and yields parsed dicts.",
    "Write a Python function `slugify(text)` that converts titles to lowercase hyphen-separated ASCII slugs.",
    "Implement a Python `CircuitBreaker` class with CLOSED, OPEN, and HALF_OPEN states.",
    "Write a FastAPI dependency function `require_api_key` that validates the `X-API-Key` header.",
    "Write a FastAPI middleware that logs HTTP method, path, status code, and latency in milliseconds.",
    "Write a FastAPI endpoint that streams newline-delimited JSON using `StreamingResponse`.",
    "Write a Pydantic v2 model `UserCreate` with email normalization and password length validation.",
    "Write a Python `sqlite3` helper class that initializes a `tasks` table and supports CRUD operations.",
    "Write a Python `argparse` CLI script with subcommands `init`, `run`, and `status`.",
    "Write a Python script using `pathlib` to find duplicate files in a directory by SHA-256 hash.",
    "Write a `pytest` fixture that creates a temporary SQLite database and yields a connection.",
    "Write `pytest` parametrized unit tests for a `clamp(value, low, high)` function including edge cases.",
    "Write a PostgreSQL query to find the top 3 highest-paid employees per department using `DENSE_RANK`.",
    "Write a PostgreSQL query to compute daily active users and 7-day rolling averages.",
    "Write a PostgreSQL query using `ON CONFLICT DO UPDATE` to maintain user login counts.",
    "Write a bash script with `set -euo pipefail` that backs up a directory into a timestamped tar.gz.",
    "Write a clean multi-stage `Dockerfile` for a Python FastAPI app using a non-root user.",
    "Write a Python function `diff_dicts(old, new)` returning added, removed, and changed keys.",
    "Implement Dijkstra's shortest path algorithm in Python using `heapq`.",
    "Write a Python function to compute Levenshtein edit distance between two strings.",
    "Implement a Python `EventBus` class with `subscribe`, `unsubscribe`, and `publish`.",
    "Write a Python function to check balanced brackets `()[]{}` and return the first mismatch index.",
    "Write a Python function `redact_secrets(data)` that recursively masks password and token keys.",
    "Implement a Python `ConsistentHashRing` with virtual nodes and `get_node(key)`.",
    "Explain how HTTPS TLS handshakes work in 6 clear bullet points.",
    "Explain the difference between processes, threads, and async coroutines in Python.",
    "Explain how B-tree indexes speed up SQL range queries in 5 concise bullets.",
    "Explain how KV caching avoids recomputing past attention keys and values during LLM decoding.",
    "Write a concise summary of how Git stores commits, trees, and blobs under the hood.",
    "Compare REST APIs, GraphQL, and gRPC in a short structured breakdown.",
    "Write a 3-paragraph explanation of why airplanes generate lift for a high school student.",
    "Explain the CAP theorem in distributed systems with concrete database examples.",
]


def format_chatml(user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def collect_diverse_prompts(rng: random.Random) -> tuple[list[str], list[str]]:
    """Gather ~650 diverse coding + general prompts, split into train and val."""
    code_prompts: list[str] = []
    general_prompts: list[str] = []

    try:
        log("Loading Python coding prompts from iamtarun/python_code_instructions_18k_alpaca...")
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        indices = list(range(len(ds_code)))
        rng.shuffle(indices)
        for idx in indices:
            row = ds_code[idx]
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            text = f"{instr}\n\nInput:\n{inp}" if inp else instr
            if 25 <= len(text) <= 450:
                code_prompts.append(text)
            if len(code_prompts) >= NUM_CODE_PROMPTS + 20:
                break
        log(f"Collected {len(code_prompts)} coding prompts from HF.")
    except Exception as e:
        log(f"Warning: coding dataset load failed ({e}); using curated prompts.")

    try:
        log("Loading general instruct prompts from tatsu-lab/alpaca...")
        ds_gen = load_dataset("tatsu-lab/alpaca", split="train")
        indices = list(range(len(ds_gen)))
        rng.shuffle(indices)
        for idx in indices:
            row = ds_gen[idx]
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            text = f"{instr}\n\n{inp}" if inp else instr
            if 25 <= len(text) <= 450:
                general_prompts.append(text)
            if len(general_prompts) >= NUM_GENERAL_PROMPTS + 20:
                break
        log(f"Collected {len(general_prompts)} general prompts from HF.")
    except Exception as e:
        log(f"Warning: general dataset load failed ({e}); continuing with available prompts.")

    val_prompts = code_prompts[:20] + general_prompts[:20]
    train_prompts = code_prompts[20:] + general_prompts[20:] + CURATED_PROMPTS
    rng.shuffle(train_prompts)
    rng.shuffle(val_prompts)

    # Fallback safety if both HF downloads failed
    if not val_prompts:
        val_prompts = CURATED_PROMPTS[:12]
        train_prompts = CURATED_PROMPTS[12:]

    log(f"Final prompt split: {len(train_prompts)} train, {len(val_prompts)} val")
    return train_prompts, val_prompts


# ---------------------------------------------------------------------------
# Custom Multi-Token Architectures (exact PyTorch <-> MLX weight parity)
# ---------------------------------------------------------------------------


class MedusaResBlock(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(F.silu(self.linear(x)))


class MedusaHeads(nn.Module):
    """Standard Medusa: K independent parallel heads predicting t+2..t+K+1 from h_t alone."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList([MedusaResBlock(hidden_size, dropout=dropout) for _ in range(num_layers)])
                for _ in range(num_heads)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_heads)])

    def forward_head(self, k: int, h: torch.Tensor) -> torch.Tensor:
        x = h
        for blk in self.blocks[k]:
            x = blk(x)
        return self.norms[k](x)

    def forward_logits(self, h: torch.Tensor, lm_head: nn.Module) -> list[torch.Tensor]:
        dtype = lm_head.weight.dtype
        return [lm_head(self.forward_head(k, h).to(dtype)) for k in range(self.num_heads)]


class HydraStepHead(nn.Module):
    """Single lightweight bottleneck MLP step conditioning hidden state `s` on `embed(prev_tok)`."""

    def __init__(self, hidden_size: int, bottleneck: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed_norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size * 2, bottleneck)
        self.fc2 = nn.Linear(bottleneck, hidden_size)
        self.res = nn.Linear(hidden_size, hidden_size)
        self.out_norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        # Near-identity initialization on residual outputs for rock-solid convergence
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)

    def forward(self, state: torch.Tensor, tok_embed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.embed_norm(tok_embed)
        u = F.silu(self.fc1(torch.cat([state, e], dim=-1)))
        state = state + self.drop(self.fc2(u))
        state = state + self.drop(F.silu(self.res(state)))
        return state, self.out_norm(state)


class HydraHeads(nn.Module):
    """Hydra: K sequential token-conditioned MLP heads (0 attention layers!).

    - Step 0: (h_t, embed(t+1)) -> state_0 -> logits for t+2
    - Step 1: (state_0, embed(t+2)) -> state_1 -> logits for t+3
    - Step 2: (state_1, embed(t+3)) -> state_2 -> logits for t+4
    - Step 3: (state_2, embed(t+4)) -> state_3 -> logits for t+5
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        bottleneck: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.bottleneck = bottleneck
        self.steps = nn.ModuleList(
            [HydraStepHead(hidden_size, bottleneck=bottleneck, dropout=dropout) for _ in range(num_heads)]
        )

    def forward_teacher_forced(
        self,
        h_t: torch.Tensor,
        cond_embeds: torch.Tensor,
        lm_head: nn.Module,
    ) -> list[torch.Tensor]:
        """cond_embeds: [B, K, H] containing [embed(t+1), embed(t+2), ..., embed(t+K)]."""
        dtype = lm_head.weight.dtype
        state = h_t
        logits_out: list[torch.Tensor] = []
        for k, step in enumerate(self.steps):
            state, h_out = step(state, cond_embeds[:, k, :])
            logits_out.append(lm_head(h_out.to(dtype)))
        return logits_out

    @torch.no_grad()
    def forward_autoregressive(
        self,
        h_t: torch.Tensor,
        t1_ids: torch.Tensor,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
    ) -> list[torch.Tensor]:
        """True inference-time rollout (no teacher forcing for k>=1) for honest validation accuracy."""
        dtype = lm_head.weight.dtype
        state = h_t
        curr_tok = t1_ids
        logits_out: list[torch.Tensor] = []
        for step in self.steps:
            e = embed_tokens(curr_tok).float()
            state, h_out = step(state, e)
            lg = lm_head(h_out.to(dtype))
            logits_out.append(lg)
            curr_tok = lg.argmax(dim=-1)
        return logits_out


# ---------------------------------------------------------------------------
# Phase 1: Fast Self-Distillation & Hidden State Extraction
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_self_distilled(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int,
    label: str,
) -> list[tuple[list[int], int]]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    results: list[tuple[list[int], int]] = []
    t0 = time.perf_counter()
    total_gen_tokens = 0

    for start in range(0, len(prompts), batch_size):
        batch = [format_chatml(p) for p in prompts[start : start + batch_size]]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384,
        ).to(model.device)
        padded_len = enc.input_ids.shape[1]

        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for i in range(len(batch)):
            real_prompt_len = int(enc.attention_mask[i].sum().item())
            pad_off = padded_len - real_prompt_len
            seq = gen[i, pad_off:].tolist()
            asst = seq[real_prompt_len:]
            if tokenizer.eos_token_id in asst:
                asst = asst[: asst.index(tokenizer.eos_token_id) + 1]
            if len(asst) >= NUM_HEADS + 4:
                results.append((seq[:real_prompt_len] + asst, real_prompt_len))
                total_gen_tokens += len(asst)

        done = min(start + batch_size, len(prompts))
        if done % (batch_size * 4) == 0 or done == len(prompts):
            elapsed = time.perf_counter() - t0
            log(
                f"[{label}] {done}/{len(prompts)} prompts | {total_gen_tokens:,} tokens "
                f"| {total_gen_tokens / max(elapsed, 1e-3):.1f} tok/s | {elapsed:.1f}s"
            )
    return results


@torch.no_grad()
def extract_cached_dataset(
    model: Any,
    sequences: list[tuple[list[int], int]],
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (H [N, D] fp16, cond_ids [N, K] int32, targets [N, K] int32) on CPU.

    At position p (predicting t+1 at seq[p+1]):
      - cond_ids[i] = [seq[p+1], seq[p+2], ..., seq[p+K]]   (tokens t+1 .. t+K)
      - targets[i]  = [seq[p+2], seq[p+3], ..., seq[p+K+1]] (tokens t+2 .. t+K+1)
    """
    all_h: list[torch.Tensor] = []
    all_cond: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []

    for idx, (seq, prompt_len) in enumerate(sequences):
        start_p = prompt_len - 1
        end_p = len(seq) - (num_heads + 1)
        if end_p <= start_p:
            continue
        ids = torch.tensor([seq], device=model.device, dtype=torch.long)
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[-1][0, start_p:end_p].detach().to(dtype=torch.float16, device="cpu")
        all_h.append(h)

        cond = torch.stack(
            [torch.tensor(seq[start_p + k + 1 : end_p + k + 1], dtype=torch.int32) for k in range(num_heads)],
            dim=-1,
        )
        tgt = torch.stack(
            [torch.tensor(seq[start_p + k + 2 : end_p + k + 2], dtype=torch.int32) for k in range(num_heads)],
            dim=-1,
        )
        all_cond.append(cond)
        all_y.append(tgt)

        if (idx + 1) % 150 == 0 or (idx + 1) == len(sequences):
            log(f"Extracted hidden states for {idx + 1}/{len(sequences)} sequences...")

    return torch.cat(all_h, dim=0), torch.cat(all_cond, dim=0), torch.cat(all_y, dim=0)


# ---------------------------------------------------------------------------
# Phase 2 & 3: Training & Honest Evaluation (including Hydra Free-Running AR Eval!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_medusa(
    medusa: MedusaHeads,
    lm_head: nn.Module,
    val_h: torch.Tensor,
    val_y: torch.Tensor,
    batch_size: int = 512,
) -> dict[str, Any]:
    medusa.eval()
    device = lm_head.weight.device
    k_heads = medusa.num_heads
    top1 = [0] * k_heads
    top5 = [0] * k_heads
    chain_acc = 0
    total = val_h.shape[0]
    total_loss = 0.0

    for start in range(0, total, batch_size):
        bh = val_h[start : start + batch_size].to(device, dtype=torch.float32)
        by = val_y[start : start + batch_size].to(device, dtype=torch.long)
        logits_list = medusa.forward_logits(bh, lm_head)
        alive = torch.ones(bh.shape[0], device=device, dtype=torch.bool)
        for k, lg in enumerate(logits_list):
            lg_f = lg.float()
            total_loss += F.cross_entropy(lg_f, by[:, k], reduction="sum").item()
            hit = lg_f.argmax(dim=-1) == by[:, k]
            top1[k] += int(hit.sum().item())
            alive = alive & hit
            chain_acc += int(alive.sum().item())
            t5 = (lg_f.topk(5, dim=-1).indices == by[:, k].unsqueeze(-1)).any(dim=-1)
            top5[k] += int(t5.sum().item())

    return {
        "val_loss": round(total_loss / max(total * k_heads, 1), 4),
        "top1": [round(c / max(total, 1), 4) for c in top1],
        "top5": [round(c / max(total, 1), 4) for c in top5],
        "expected_chain_tok_per_step": round(1.0 + chain_acc / max(total, 1), 3),
    }


@torch.no_grad()
def eval_hydra(
    hydra: HydraHeads,
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    val_h: torch.Tensor,
    val_cond: torch.Tensor,
    val_y: torch.Tensor,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate Hydra BOTH teacher-forced (val_loss) AND true free-running autoregressive rollout!"""
    hydra.eval()
    device = lm_head.weight.device
    k_heads = hydra.num_heads
    tf_top1 = [0] * k_heads
    ar_top1 = [0] * k_heads
    ar_top5 = [0] * k_heads
    chain_acc = 0
    total = val_h.shape[0]
    total_loss = 0.0

    for start in range(0, total, batch_size):
        bh = val_h[start : start + batch_size].to(device, dtype=torch.float32)
        bc = val_cond[start : start + batch_size].to(device, dtype=torch.long)
        by = val_y[start : start + batch_size].to(device, dtype=torch.long)

        # Teacher-forced loss
        ce = embed_tokens(bc).float()
        tf_logits = hydra.forward_teacher_forced(bh, ce, lm_head)
        for k, lg in enumerate(tf_logits):
            lg_f = lg.float()
            total_loss += F.cross_entropy(lg_f, by[:, k], reduction="sum").item()
            tf_top1[k] += int((lg_f.argmax(dim=-1) == by[:, k]).sum().item())

        # True inference-time free-running autoregressive rollout starting from exact t+1
        ar_logits = hydra.forward_autoregressive(bh, bc[:, 0], embed_tokens, lm_head)
        alive = torch.ones(bh.shape[0], device=device, dtype=torch.bool)
        for k, lg in enumerate(ar_logits):
            lg_f = lg.float()
            hit = lg_f.argmax(dim=-1) == by[:, k]
            ar_top1[k] += int(hit.sum().item())
            alive = alive & hit
            chain_acc += int(alive.sum().item())
            t5 = (lg_f.topk(5, dim=-1).indices == by[:, k].unsqueeze(-1)).any(dim=-1)
            ar_top5[k] += int(t5.sum().item())

    return {
        "val_loss": round(total_loss / max(total * k_heads, 1), 4),
        "teacher_forced_top1": [round(c / max(total, 1), 4) for c in tf_top1],
        "top1": [round(c / max(total, 1), 4) for c in ar_top1],
        "top5": [round(c / max(total, 1), 4) for c in ar_top5],
        "expected_chain_tok_per_step": round(1.0 + chain_acc / max(total, 1), 3),
    }


def train_medusa(
    medusa: MedusaHeads,
    lm_head: nn.Module,
    train_h: torch.Tensor,
    train_y: torch.Tensor,
    val_h: torch.Tensor,
    val_y: torch.Tensor,
    *,
    epochs: int,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    noise_std: float = 0.015,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    device = lm_head.weight.device
    medusa.to(device)
    optimizer = torch.optim.AdamW(medusa.parameters(), lr=lr, weight_decay=0.02)
    steps_per_epoch = math.ceil(train_h.shape[0] / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs * steps_per_epoch, 1))
    head_weights = [0.85**k for k in range(medusa.num_heads)]

    history: list[dict[str, Any]] = []
    best_tok_step = -1.0
    best_metrics: dict[str, Any] = {}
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
            if noise_std > 0:
                bh = bh + noise_std * torch.randn_like(bh)
            by = train_y[idx].to(device, dtype=torch.long)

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

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            vm = eval_medusa(medusa, lm_head, val_h, val_y)
            rec = {"epoch": epoch, "train_loss": round(ep_loss / max(batches, 1), 4), **vm}
            history.append(rec)
            log(
                f"[Medusa] Ep {epoch:02d}/{epochs} | tr={rec['train_loss']:.3f} | val={rec['val_loss']:.3f} "
                f"| top1={rec['top1']} | top5={rec['top5']} | E[tok/step]={rec['expected_chain_tok_per_step']:.3f}"
            )
            if vm["expected_chain_tok_per_step"] > best_tok_step:
                best_tok_step = vm["expected_chain_tok_per_step"]
                best_metrics = vm
                best_state = {k: v.detach().cpu().clone() for k, v in medusa.state_dict().items()}

    if best_state is not None:
        medusa.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return history, best_metrics


def train_hydra(
    hydra: HydraHeads,
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    train_h: torch.Tensor,
    train_cond: torch.Tensor,
    train_y: torch.Tensor,
    val_h: torch.Tensor,
    val_cond: torch.Tensor,
    val_y: torch.Tensor,
    *,
    epochs: int,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    noise_std: float = 0.015,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    device = lm_head.weight.device
    hydra.to(device)
    optimizer = torch.optim.AdamW(hydra.parameters(), lr=lr, weight_decay=0.02)
    steps_per_epoch = math.ceil(train_h.shape[0] / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs * steps_per_epoch, 1))
    head_weights = [0.85**k for k in range(hydra.num_heads)]

    history: list[dict[str, Any]] = []
    best_tok_step = -1.0
    best_metrics: dict[str, Any] = {}
    best_state = None
    n = train_h.shape[0]

    for epoch in range(1, epochs + 1):
        hydra.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        batches = 0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bh = train_h[idx].to(device, dtype=torch.float32)
            if noise_std > 0:
                bh = bh + noise_std * torch.randn_like(bh)
            bc = train_cond[idx].to(device, dtype=torch.long)
            by = train_y[idx].to(device, dtype=torch.long)

            with torch.no_grad():
                ce = embed_tokens(bc).float()

            optimizer.zero_grad(set_to_none=True)
            logits_list = hydra.forward_teacher_forced(bh, ce, lm_head)
            loss = sum(
                head_weights[k] * F.cross_entropy(logits_list[k].float(), by[:, k])
                for k in range(hydra.num_heads)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hydra.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            batches += 1

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            vm = eval_hydra(hydra, embed_tokens, lm_head, val_h, val_cond, val_y)
            rec = {"epoch": epoch, "train_loss": round(ep_loss / max(batches, 1), 4), **vm}
            history.append(rec)
            log(
                f"[Hydra ] Ep {epoch:02d}/{epochs} | tr={rec['train_loss']:.3f} | val={rec['val_loss']:.3f} "
                f"| AR-top1={rec['top1']} | AR-top5={rec['top5']} | E[tok/step]={rec['expected_chain_tok_per_step']:.3f}"
            )
            if vm["expected_chain_tok_per_step"] > best_tok_step:
                best_tok_step = vm["expected_chain_tok_per_step"]
                best_metrics = vm
                best_state = {k: v.detach().cpu().clone() for k, v in hydra.state_dict().items()}

    if best_state is not None:
        hydra.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return history, best_metrics


def save_fp16_safetensors(model: nn.Module, path: Path, metadata: dict[str, str]) -> dict[str, Any]:
    tensors = {k: v.detach().to(device="cpu", dtype=torch.float16).contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(path), metadata=metadata)
    raw = path.read_bytes()
    full_sha = hashlib.sha256(raw).hexdigest()
    chunk_bytes = 20 * 1024 * 1024
    chunks_dir = path.parent / f"{path.stem}_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[dict[str, Any]] = []
    for idx, off in enumerate(range(0, len(raw), chunk_bytes)):
        part = raw[off : off + chunk_bytes]
        part_name = f"{path.stem}.part{idx:03d}"
        part_path = chunks_dir / part_name
        part_path.write_bytes(part)
        chunks.append(
            {
                "name": part_name,
                "remote_path": str(part_path),
                "bytes": len(part),
                "sha256": hashlib.sha256(part).hexdigest(),
            }
        )
    return {
        "path": str(path),
        "filename": path.name,
        "bytes": len(raw),
        "mb": round(len(raw) / (1024 * 1024), 2),
        "sha256": full_sha,
        "num_tensors": len(tensors),
        "chunks": chunks,
    }


def main() -> int:
    wall_t0 = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available(), "CUDA GPU required."
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    log(f"Starting TokenBoost 3B Trainer on {gpu_name} (torch {torch.__version__})")

    rng = random.Random(SEED)
    train_prompts, val_prompts = collect_diverse_prompts(rng)

    log(f"Loading frozen target model: {MODEL_ID} (float16 + sdpa)")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hidden_size = int(model.config.hidden_size)
    log(f"Model loaded: hidden_size={hidden_size}, vocab={model.config.vocab_size}")

    # Preflight sanity check
    warm = tokenizer(format_chatml("Say hello."), return_tensors="pt").to("cuda")
    with torch.no_grad():
        wo = model(**warm, output_hidden_states=True)
        assert not torch.isnan(wo.logits).any(), "NaN in target logits!"
        h_diff = (model.lm_head(wo.hidden_states[-1]) - wo.logits).abs().max().item()
        log(f"Preflight sanity |lm_head(h) - logits|_max = {h_diff:.6f}")
        assert h_diff < 1e-2

    # Phase 1: Self-distillation
    t_gen0 = time.perf_counter()
    train_seqs = generate_self_distilled(
        model, tokenizer, train_prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=GEN_BATCH_SIZE, label="train"
    )
    val_seqs = generate_self_distilled(
        model, tokenizer, val_prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=GEN_BATCH_SIZE, label="val"
    )
    gen_seconds = time.perf_counter() - t_gen0
    sample0 = tokenizer.decode(train_seqs[0][0][train_seqs[0][1]:], skip_special_tokens=True)
    log(f"Self-distillation done in {gen_seconds:.1f}s. Sample[0]: {sample0[:120]!r}")

    t_ext0 = time.perf_counter()
    train_h, train_cond, train_y = extract_cached_dataset(model, train_seqs, NUM_HEADS)
    val_h, val_cond, val_y = extract_cached_dataset(model, val_seqs, NUM_HEADS)
    ext_seconds = time.perf_counter() - t_ext0
    n_train = int(train_h.shape[0])
    n_val = int(val_h.shape[0])
    log(
        f"Cached hidden dataset in {ext_seconds:.1f}s: train={n_train:,} tokens "
        f"({train_h.nbytes / 1e6:.1f} MB), val={n_val:,} tokens"
    )

    # Keep only embed_tokens and lm_head on GPU; free the 36 transformer layers to reclaim ~5.5 GB VRAM!
    embed_tokens = model.model.embed_tokens
    lm_head = model.lm_head
    del model.model.layers
    gc.collect()
    torch.cuda.empty_cache()
    log("Freed 36 frozen transformer layers; kept embed_tokens & lm_head on GPU for fast head training.")

    # Phase 2: Train Standard Medusa Heads
    medusa = MedusaHeads(hidden_size=hidden_size, num_heads=NUM_HEADS, num_layers=2, dropout=0.10)
    medusa_params = sum(p.numel() for p in medusa.parameters())
    untrained_medusa = eval_medusa(medusa.to("cuda"), lm_head, val_h, val_y)
    log(f"Untrained Medusa ({medusa_params:,} params): {untrained_medusa}")

    t_m0 = time.perf_counter()
    medusa_hist, medusa_best = train_medusa(
        medusa, lm_head, train_h, train_y, val_h, val_y, epochs=EPOCHS
    )
    medusa_train_s = time.perf_counter() - t_m0
    medusa_artifact = save_fp16_safetensors(
        medusa,
        OUT_DIR / "medusa_qwen25_3b.safetensors",
        metadata={
            "arch": "medusa",
            "base_model": MODEL_ID,
            "hidden_size": str(hidden_size),
            "num_heads": str(NUM_HEADS),
            "num_layers": "2",
        },
    )
    log(f"Saved Medusa checkpoint: {medusa_artifact}")
    medusa.to("cpu")
    torch.cuda.empty_cache()

    # Phase 3: Train Hydra Token-Conditioned Heads
    hydra = HydraHeads(hidden_size=hidden_size, num_heads=NUM_HEADS, bottleneck=1024, dropout=0.10)
    hydra_params = sum(p.numel() for p in hydra.parameters())
    untrained_hydra = eval_hydra(hydra.to("cuda"), embed_tokens, lm_head, val_h, val_cond, val_y)
    log(f"Untrained Hydra ({hydra_params:,} params): {untrained_hydra}")

    t_h0 = time.perf_counter()
    hydra_hist, hydra_best = train_hydra(
        hydra, embed_tokens, lm_head, train_h, train_cond, train_y, val_h, val_cond, val_y, epochs=EPOCHS
    )
    hydra_train_s = time.perf_counter() - t_h0
    hydra_artifact = save_fp16_safetensors(
        hydra,
        OUT_DIR / "hydra_qwen25_3b.safetensors",
        metadata={
            "arch": "hydra",
            "base_model": MODEL_ID,
            "hidden_size": str(hidden_size),
            "num_heads": str(NUM_HEADS),
            "bottleneck": "1024",
        },
    )
    log(f"Saved Hydra checkpoint: {hydra_artifact}")

    metrics = {
        "gpu_name": gpu_name,
        "base_model": MODEL_ID,
        "hidden_size": hidden_size,
        "num_heads": NUM_HEADS,
        "train_prompts": len(train_seqs),
        "val_prompts": len(val_seqs),
        "train_tokens": n_train,
        "val_tokens": n_val,
        "gen_seconds": round(gen_seconds, 1),
        "extract_seconds": round(ext_seconds, 1),
        "medusa": {
            "params": medusa_params,
            "train_seconds": round(medusa_train_s, 1),
            "untrained_val": untrained_medusa,
            "best_val": medusa_best,
            "history": medusa_hist,
            "artifact": medusa_artifact,
        },
        "hydra": {
            "params": hydra_params,
            "train_seconds": round(hydra_train_s, 1),
            "untrained_val": untrained_hydra,
            "best_val": hydra_best,
            "history": hydra_hist,
            "artifact": hydra_artifact,
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "wall_seconds": round(time.perf_counter() - wall_t0, 1),
    }

    metrics_path = OUT_DIR / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"Done! Total wall time: {metrics['wall_seconds']}s. Metrics saved to {metrics_path}")
    print("TRAIN3B_METRICS_START", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    print("TRAIN3B_METRICS_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
