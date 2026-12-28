#!/usr/bin/env python3
"""Colab T4 Wall-Clock Benchmark of our trained V2 Medusa & Hydra-Parallel heads on Qwen2.5-3B-Instruct.

Measures Baseline vs. Medusa V2 (k=3, k=4) vs. Hydra-Parallel V2 (k=3, k=4) on the exact same
12 held-out coding + general prompts used on Apple Silicon M4, verifying exact token match
and real GPU wall-clock speedup on Tesla T4.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SYSTEM_PROMPT = "You are a helpful, concise assistant."

EVAL_PROMPTS: list[dict[str, str]] = [
    {"id": "py_lru_ttl", "domain": "code", "prompt": "Write a clean Python class `TTLCache` using `collections.OrderedDict` that supports `get(key, now)` and `put(key, value, ttl, now)` and removes expired entries before evicting the least-recently-used live key."},
    {"id": "py_token_bucket", "domain": "code", "prompt": "Implement a thread-safe Python `TokenBucket` rate limiter class with `rate`, `capacity`, `allow(cost=1.0)`, and `wait_time(cost=1.0)` using `time.monotonic` and `threading.Lock`."},
    {"id": "fastapi_crud", "domain": "code", "prompt": "Write a FastAPI router with Pydantic v2 models for managing background jobs: `POST /jobs`, `GET /jobs/{job_id}`, and `DELETE /jobs/{job_id}` using an in-memory dict store and proper 404/409 HTTPException responses."},
    {"id": "pytest_suite", "domain": "code", "prompt": "Write a concise `pytest` test file for a `parse_duration(text: str) -> int` function that parses strings like '30s', '5m', '2h', '1h30m' into seconds and raises ValueError on invalid inputs. Use `@pytest.mark.parametrize`."},
    {"id": "sql_window", "domain": "code", "prompt": "Write a PostgreSQL query using CTEs and window functions to compute each customer_id's 30-day total spend, rolling 3-order average, and rank within their country by 30-day spend."},
    {"id": "bugfix_intervals", "domain": "code", "prompt": "Fix the bugs in this Python function that merges overlapping closed intervals without mutating the input list, and briefly explain each bug:\n```python\ndef merge_intervals(intervals):\n    intervals.sort()\n    out = [intervals[0]]\n    for s, e in intervals[1:]:\n        if s < out[-1][1]:\n            out[-1] = (out[-1][0], e)\n        else:\n            out.append((s, e))\n    return out\n```"},
    {"id": "explain_spec_decoding", "domain": "general", "prompt": "In 6 concise bullet points, explain why local LLM generation on Apple Silicon is memory-bandwidth bound and how speculative decoding guarantees mathematically identical outputs."},
    {"id": "study_plan_calc", "domain": "general", "prompt": "Create a structured 5-day study plan for a high school student preparing for a Pre-Calculus exam covering trigonometry identities, polar coordinates, and vectors, with 45-minute daily sessions."},
    {"id": "science_batteries", "domain": "general", "prompt": "Explain how lithium-ion batteries store and release energy, why cold weather reduces their range, and two engineering ways modern EVs manage battery temperature."},
    {"id": "product_checklist", "domain": "general", "prompt": "Write a crisp 8-item pre-launch engineering checklist for deploying a solo developer's web application to production for the first time."},
    {"id": "math_probability", "domain": "general", "prompt": "Solve step by step: A bag has 5 red marbles and 3 blue marbles. If you draw two marbles without replacement, what is the probability that they are different colors? Verify your answer by summing all cases."},
    {"id": "short_scifi", "domain": "general", "prompt": "Write a vivid 120-word micro-story about an engineer on a quiet lunar relay station who notices a repeating pattern hidden inside cosmic background noise."},
]


def format_chatml(p: str) -> str:
    return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"


def crop_kv_cache(kv: Any, new_len: int) -> Any:
    if hasattr(kv, "layers"):
        for layer in kv.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[:, :, :new_len, :]
                layer.values = layer.values[:, :, :new_len, :]
        return kv
    if hasattr(kv, "key_cache"):
        for i in range(len(kv.key_cache)):
            kv.key_cache[i] = kv.key_cache[i][:, :, :new_len, :]
            kv.value_cache[i] = kv.value_cache[i][:, :, :new_len, :]
        return kv
    return tuple((k[:, :, :new_len, :], v[:, :, :new_len, :]) for k, v in kv)


class ResBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.linear(x))


class MedusaHeads(nn.Module):
    def __init__(self, hidden_size: int = 2048, num_heads: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.blocks = nn.ModuleList([nn.ModuleList([ResBlock(hidden_size) for _ in range(num_layers)]) for _ in range(num_heads)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_heads)])

    def predict_hidden(self, h: torch.Tensor, k: int) -> torch.Tensor:
        outs = []
        for i in range(k):
            x = h
            for blk in self.blocks[i]:
                x = blk(x)
            outs.append(self.norms[i](x))
        return torch.cat(outs, dim=0)  # [k, H]


class HydraParallelHeads(nn.Module):
    def __init__(self, hidden_size: int = 2048, num_heads: int = 4, bottleneck: int = 1024, num_layers: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.embed_norm = nn.LayerNorm(hidden_size)
        self.fuse_fc1 = nn.Linear(hidden_size * 2, bottleneck)
        self.fuse_fc2 = nn.Linear(bottleneck, hidden_size)
        self.fuse_norm = nn.LayerNorm(hidden_size)
        self.blocks = nn.ModuleList([nn.ModuleList([ResBlock(hidden_size) for _ in range(num_layers)]) for _ in range(num_heads)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_heads)])

    def predict_hidden(self, h: torch.Tensor, t1_emb: torch.Tensor, k: int) -> torch.Tensor:
        e = self.embed_norm(t1_emb)
        u = F.silu(self.fuse_fc1(torch.cat([h, e], dim=-1)))
        z = self.fuse_norm(h + self.fuse_fc2(u))
        outs = []
        for i in range(k):
            x = z
            for blk in self.blocks[i]:
                x = blk(x)
            outs.append(self.norms[i](x))
        return torch.cat(outs, dim=0)  # [k, H]


@torch.no_grad()
def run_baseline(model: Any, ids: torch.Tensor, max_new: int, eos: int) -> dict[str, Any]:
    out = model(input_ids=ids, use_cache=True)
    kv = out.past_key_values
    tok = int(out.logits[0, -1].argmax().item())
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen = [tok]
    steps = 1
    while len(gen) < max_new and tok != eos:
        out = model(input_ids=torch.tensor([[tok]], device=ids.device), past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        tok = int(out.logits[0, -1].argmax().item())
        gen.append(tok)
        steps += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"tokens": gen, "num_tokens": len(gen), "steps": steps, "tok_step": 1.0, "elapsed_s": dt, "tok_s": len(gen) / max(dt, 1e-6)}


@torch.no_grad()
def run_spec(model: Any, heads: Any, kind: str, ids: torch.Tensor, max_new: int, eos: int, k: int) -> dict[str, Any]:
    dev = ids.device
    out = model(input_ids=ids, use_cache=True, output_hidden_states=True)
    kv = out.past_key_values
    past_len = ids.shape[1]
    t1 = int(out.logits[0, -1].argmax().item())
    last_h = out.hidden_states[-1][0, -1:, :]  # [1, H]
    embed_fn = model.model.embed_tokens
    lm_head = model.lm_head

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen: list[int] = []
    steps = 0
    while len(gen) < max_new:
        if t1 == eos:
            gen.append(t1)
            break
        if kind == "hydra_parallel":
            e1 = embed_fn(torch.tensor([t1], device=dev))
            hs = heads.predict_hidden(last_h, e1, k)
        else:
            hs = heads.predict_hidden(last_h, k)
        drafts = lm_head(hs).argmax(dim=-1).tolist()
        cand = [t1, *drafts]
        out = model(input_ids=torch.tensor([cand], device=dev), past_key_values=kv, use_cache=True, output_hidden_states=True)
        kv = out.past_key_values
        steps += 1
        preds = out.logits[0].argmax(dim=-1).tolist()
        n_acc = 0
        for i, d in enumerate(drafts):
            if d == preds[i]:
                n_acc += 1
            else:
                break
        stop = False
        for tok in cand[: 1 + n_acc]:
            gen.append(tok)
            if tok == eos or len(gen) >= max_new:
                stop = True
                break
        if stop:
            break
        past_len += 1 + n_acc
        kv = crop_kv_cache(kv, past_len)
        t1 = preds[n_acc]
        last_h = out.hidden_states[-1][0, n_acc : n_acc + 1, :]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"tokens": gen, "num_tokens": len(gen), "steps": steps, "tok_step": len(gen) / max(steps, 1), "elapsed_s": dt, "tok_s": len(gen) / max(dt, 1e-6)}


def main() -> int:
    gpu = torch.cuda.get_device_name(0)
    print(f"[t4-bench] GPU={gpu}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
    eos = int(tok.eos_token_id)

    med = MedusaHeads().to("cuda", dtype=torch.float16).eval()
    med.load_state_dict(load_file("/content/medusa_v2.safetensors"))
    hp = HydraParallelHeads().to("cuda", dtype=torch.float16).eval()
    hp.load_state_dict(load_file("/content/hydra_parallel_v2.safetensors"))

    # Warmup
    w_ids = tok(format_chatml("Print hello world in Python."), return_tensors="pt").input_ids.to("cuda")
    _ = run_baseline(model, w_ids, 24, eos)
    _ = run_spec(model, med, "medusa", w_ids, 24, eos, 3)
    _ = run_spec(model, hp, "hydra_parallel", w_ids, 24, eos, 3)

    modes = [
        ("baseline", None, None, 0),
        ("medusa-v2-k3", med, "medusa", 3),
        ("medusa-v2-k4", med, "medusa", 4),
        ("hydra-par-v2-k3", hp, "hydra_parallel", 3),
        ("hydra-par-v2-k4", hp, "hydra_parallel", 4),
    ]
    runs: dict[str, list[dict[str, Any]]] = {m[0]: [] for m in modes}
    base_ref: dict[str, dict[str, Any]] = {}

    for item in EVAL_PROMPTS:
        ids = tok(format_chatml(item["prompt"]), return_tensors="pt").input_ids.to("cuda")
        print(f"\n--- {item['id']} ({item['domain']}) ---", flush=True)
        for label, h_mod, kind, k in modes:
            r = run_baseline(model, ids, 160, eos) if label == "baseline" else run_spec(model, h_mod, kind, ids, 160, eos, k)
            if label == "baseline":
                base_ref[item["id"]] = r
                exact, ratio, sp = True, 1.0, 1.0
            else:
                ref = base_ref[item["id"]]["tokens"]
                exact = r["tokens"] == ref
                ratio = round(sum(1 for a, b in zip(ref, r["tokens"]) if a == b) / max(len(ref), 1), 4)
                sp = round(r["tok_s"] / max(base_ref[item["id"]]["tok_s"], 1e-6), 3)
            rec = {
                "prompt_id": item["id"],
                "domain": item["domain"],
                "num_tokens": r["num_tokens"],
                "steps": r["steps"],
                "tokens_per_step": round(r["tok_step"], 3),
                "elapsed_s": round(r["elapsed_s"], 4),
                "tok_s": round(r["tok_s"], 2),
                "speedup": sp,
                "exact_match": exact,
                "token_match_ratio": ratio,
            }
            runs[label].append(rec)
            print(f"  {label:16s} | {rec['tok_s']:6.1f} tok/s ({sp:.2f}x) | {rec['tokens_per_step']:.2f} tok/step | exact={exact} ({ratio*100:.1f}%)", flush=True)

    def summarize(rows: list[dict[str, Any]], brows: list[dict[str, Any]], dom: str | None = None) -> dict[str, Any]:
        if dom:
            rows = [r for r in rows if r["domain"] == dom]
            brows = [r for r in brows if r["domain"] == dom]
        tt = sum(r["num_tokens"] for r in rows)
        ts = sum(r["elapsed_s"] for r in rows)
        bt = sum(r["num_tokens"] for r in brows)
        bs = sum(r["elapsed_s"] for r in brows)
        agg = tt / max(ts, 1e-6)
        bagg = bt / max(bs, 1e-6)
        return {
            "agg_tok_s": round(agg, 2),
            "speedup_vs_base": round(agg / max(bagg, 1e-6), 3),
            "peak_speedup": round(max(r["speedup"] for r in rows), 3),
            "peak_tok_s": round(max(r["tok_s"] for r in rows), 2),
            "mean_tokens_per_step": round(sum(r["tokens_per_step"] for r in rows) / len(rows), 3),
            "exact_matches": f"{sum(1 for r in rows if r['exact_match'])}/{len(rows)}",
            "mean_token_match_ratio": round(sum(r["token_match_ratio"] for r in rows) / len(rows), 4),
        }

    brows = runs["baseline"]
    out = {
        "device": f"Google Colab {gpu} (fp16 + SDPA)",
        "model_id": MODEL_ID,
        "summary_overall": {lbl: summarize(rows, brows) for lbl, rows in runs.items()},
        "summary_code": {lbl: summarize(rows, brows, "code") for lbl, rows in runs.items()},
        "summary_general": {lbl: summarize(rows, brows, "general") for lbl, rows in runs.items()},
        "runs": runs,
    }
    Path("/content/t4_3b_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== T4 3B OVERALL SUMMARY ===", flush=True)
    for lbl, s in out["summary_overall"].items():
        print(f"  {lbl:16s} | {s['agg_tok_s']:6.2f} tok/s ({s['speedup_vs_base']:.2f}x, peak {s['peak_speedup']:.2f}x) | {s['mean_tokens_per_step']:.2f} tok/step | exact={s['exact_matches']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
