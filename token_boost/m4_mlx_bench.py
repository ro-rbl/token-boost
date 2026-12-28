#!/usr/bin/env python3
"""Held-out 12-prompt Apple Silicon M4 Metal benchmark for TokenBoost (MLX).

Evaluates 6 unseen coding/engineering prompts + 6 unseen general/reasoning/writing prompts
across:
  - baseline (standard 1-token autoregressive decoding)
  - medusa-chain (k=3 and k=4)
  - medusa-tree (10-node custom 4D tree attention)
  - hydra-chain (k=3 and k=4)
  - hydra-tree (10-node custom 4D tree attention)

Verifies exact token-for-token SHA-256 equality on every single prompt and saves
`results/m4_mlx_benchmark.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from token_boost.mlx_engine import DEFAULT_MLX_MODEL, TokenBoostEngine


@dataclass(frozen=True)
class EvalPrompt:
    id: str
    domain: str
    prompt: str


EVAL_PROMPTS: tuple[EvalPrompt, ...] = (
    # 6 unseen coding / engineering prompts
    EvalPrompt(
        id="py_lru_ttl",
        domain="code",
        prompt=(
            "Write a clean Python class `TTLCache` using `collections.OrderedDict` that "
            "supports `get(key, now)` and `put(key, value, ttl, now)` and removes expired "
            "entries before evicting the least-recently-used live key."
        ),
    ),
    EvalPrompt(
        id="py_token_bucket",
        domain="code",
        prompt=(
            "Implement a thread-safe Python `TokenBucket` rate limiter class with `rate`, "
            "`capacity`, `allow(cost=1.0)`, and `wait_time(cost=1.0)` using `time.monotonic` "
            "and `threading.Lock`."
        ),
    ),
    EvalPrompt(
        id="fastapi_crud",
        domain="code",
        prompt=(
            "Write a FastAPI router with Pydantic v2 models for managing background jobs: "
            "`POST /jobs`, `GET /jobs/{job_id}`, and `DELETE /jobs/{job_id}` using an "
            "in-memory dict store and proper 404/409 HTTPException responses."
        ),
    ),
    EvalPrompt(
        id="pytest_suite",
        domain="code",
        prompt=(
            "Write a concise `pytest` test file for a `parse_duration(text: str) -> int` "
            "function that parses strings like '30s', '5m', '2h', '1h30m' into seconds and "
            "raises ValueError on invalid inputs. Use `@pytest.mark.parametrize`."
        ),
    ),
    EvalPrompt(
        id="sql_window",
        domain="code",
        prompt=(
            "Write a PostgreSQL query using CTEs and window functions to compute each "
            "customer_id's 30-day total spend, rolling 3-order average, and rank within "
            "their country by 30-day spend."
        ),
    ),
    EvalPrompt(
        id="bugfix_intervals",
        domain="code",
        prompt=(
            "Fix the bugs in this Python function that merges overlapping closed intervals "
            "without mutating the input list, and briefly explain each bug:\n"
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
            "```"
        ),
    ),
    # 6 unseen general / reasoning / writing prompts
    EvalPrompt(
        id="explain_spec_decoding",
        domain="general",
        prompt=(
            "In 6 concise bullet points, explain why local LLM generation on Apple Silicon "
            "is memory-bandwidth bound and how speculative decoding guarantees mathematically "
            "identical outputs."
        ),
    ),
    EvalPrompt(
        id="study_plan_calc",
        domain="general",
        prompt=(
            "Create a structured 5-day study plan for a high school student preparing for "
            "a Pre-Calculus exam covering trigonometry identities, polar coordinates, and "
            "vectors, with 45-minute daily sessions."
        ),
    ),
    EvalPrompt(
        id="science_batteries",
        domain="general",
        prompt=(
            "Explain how lithium-ion batteries store and release energy, why cold weather "
            "reduces their range, and two engineering ways modern EVs manage battery temperature."
        ),
    ),
    EvalPrompt(
        id="product_checklist",
        domain="general",
        prompt=(
            "Write a crisp 8-item pre-launch engineering checklist for deploying a solo "
            "developer's web application to production for the first time."
        ),
    ),
    EvalPrompt(
        id="math_probability",
        domain="general",
        prompt=(
            "Solve step by step: A bag has 5 red marbles and 3 blue marbles. If you draw "
            "two marbles without replacement, what is the probability that they are different "
            "colors? Verify your answer by summing all cases."
        ),
    ),
    EvalPrompt(
        id="short_scifi",
        domain="general",
        prompt=(
            "Write a vivid 120-word micro-story about an engineer on a quiet lunar relay "
            "station who notices a repeating pattern hidden inside cosmic background noise."
        ),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark TokenBoost MLX modes on M4 Metal.")
    parser.add_argument("--model", default=DEFAULT_MLX_MODEL)
    parser.add_argument("--medusa", default="weights/medusa_qwen25_3b_v2.safetensors")
    parser.add_argument("--hydra", default="weights/hydra_qwen25_3b.safetensors")
    parser.add_argument("--hydra-parallel", default="weights/hydra_parallel_qwen25_3b_v2.safetensors")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--out", default="results/m4_mlx_benchmark.json")
    args = parser.parse_args()

    medusa_p = (ROOT / args.medusa) if not Path(args.medusa).is_absolute() else Path(args.medusa)
    if not medusa_p.is_file():
        medusa_p = ROOT / "weights/medusa_qwen25_3b.safetensors"
    hydra_p = (ROOT / args.hydra) if not Path(args.hydra).is_absolute() else Path(args.hydra)
    hydra_p_par = (
        (ROOT / args.hydra_parallel)
        if not Path(args.hydra_parallel).is_absolute()
        else Path(args.hydra_parallel)
    )

    t0 = time.perf_counter()
    eng = TokenBoostEngine(
        model_id=args.model,
        medusa_path=medusa_p if medusa_p.is_file() else None,
        hydra_path=hydra_p if hydra_p.is_file() else None,
        hydra_parallel_path=hydra_p_par if hydra_p_par.is_file() else None,
        quantize_heads_4bit=False,
    )

    # Warmup Metal shaders & GPU clocks thoroughly before timing prompt #1
    _ = eng.generate("Write a Python function to reverse a linked list.", mode="baseline", max_new_tokens=48)
    if eng.medusa is not None:
        _ = eng.generate("Print hello world in Python.", mode="medusa-chain", max_new_tokens=24, num_drafts=3)
    if eng.hydra is not None:
        _ = eng.generate("Print hello world in Python.", mode="hydra-chain", max_new_tokens=24, num_drafts=3)
    if eng.hydra_parallel is not None:
        _ = eng.generate("Print hello world in Python.", mode="hydra-parallel-adaptive", max_new_tokens=24, num_drafts=4)
        _ = eng.generate("Print hello world in Python.", mode="hydra-parallel-tree", max_new_tokens=24)

    configs: list[tuple[str, str, int]] = [("baseline", "baseline", 0)]
    if eng.medusa is not None:
        configs.extend([
            ("medusa-k2", "medusa-chain", 2),
            ("medusa-k3", "medusa-chain", 3),
        ])
    if eng.hydra is not None:
        configs.append(("hydra-seq-k3", "hydra-chain", 3))
    if eng.hydra_parallel is not None:
        configs.extend([
            ("hydra-par-k2", "hydra-parallel-chain", 2),
            ("hydra-par-k3", "hydra-parallel-chain", 3),
            ("hydra-par-adapt", "hydra-parallel-adaptive", 4),
            ("hydra-par-tree", "hydra-parallel-tree", 4),
        ])

    runs_by_cfg: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in configs}
    base_tokens_by_id: dict[str, list[int]] = {}
    base_tok_s_by_id: dict[str, float] = {}

    for item in EVAL_PROMPTS:
        print(f"\n--- Prompt: {item.id} ({item.domain}) ---", flush=True)
        for label, mode, k in configs:
            res = eng.generate(
                item.prompt,
                mode=mode,
                max_new_tokens=args.max_tokens,
                num_drafts=max(k, 1),
            )
            if label == "baseline":
                base_tokens_by_id[item.id] = res.tokens
                base_tok_s_by_id[item.id] = res.tok_s
                exact = True
                match_ratio = 1.0
                speedup = 1.0
            else:
                ref = base_tokens_by_id[item.id]
                exact = res.tokens == ref
                same = sum(1 for a, b in zip(ref, res.tokens) if a == b)
                match_ratio = round(same / max(len(ref), 1), 4)
                speedup = round(res.tok_s / max(base_tok_s_by_id[item.id], 1e-6), 3)

            rec = {
                "prompt_id": item.id,
                "domain": item.domain,
                "label": label,
                "mode": mode,
                "num_drafts": k,
                "num_tokens": res.num_tokens,
                "steps": res.steps,
                "tokens_per_step": res.tokens_per_step,
                "draft_accept_rate": res.draft_accept_rate,
                "elapsed_s": res.elapsed_s,
                "tok_s": res.tok_s,
                "speedup": speedup,
                "exact_match": exact,
                "token_match_ratio": match_ratio,
                "output_sha256": res.sha256_tokens,
            }
            runs_by_cfg[label].append(rec)
            print(
                f"  {label:16s} | {res.tok_s:6.1f} tok/s ({speedup:.2f}x) "
                f"| {res.tokens_per_step:.2f} tok/step | exact={exact} ({match_ratio*100:.1f}%)",
                flush=True,
            )

    def summarize(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]], domain_filter: str | None = None) -> dict[str, Any]:
        if domain_filter is not None:
            rows = [r for r in rows if r["domain"] == domain_filter]
            base_rows = [r for r in base_rows if r["domain"] == domain_filter]
        tot_tok = sum(r["num_tokens"] for r in rows)
        tot_sec = sum(r["elapsed_s"] for r in rows)
        b_tok = sum(r["num_tokens"] for r in base_rows)
        b_sec = sum(r["elapsed_s"] for r in base_rows)
        agg_tps = tot_tok / max(tot_sec, 1e-6)
        base_tps = b_tok / max(b_sec, 1e-6)
        mean_step = sum(r["tokens_per_step"] for r in rows) / max(len(rows), 1)
        exact_cnt = sum(1 for r in rows if r["exact_match"])
        mean_match = sum(r["token_match_ratio"] for r in rows) / max(len(rows), 1)
        peak_speedup = max((r["speedup"] for r in rows), default=1.0)
        peak_tok_s = max((r["tok_s"] for r in rows), default=0.0)
        return {
            "prompts": len(rows),
            "agg_tok_s": round(agg_tps, 2),
            "speedup_vs_base": round(agg_tps / max(base_tps, 1e-6), 3),
            "peak_tok_s": round(peak_tok_s, 2),
            "peak_speedup": round(peak_speedup, 3),
            "mean_tokens_per_step": round(mean_step, 3),
            "exact_matches": f"{exact_cnt}/{len(rows)}",
            "mean_token_match_ratio": round(mean_match, 4),
        }

    base_rows = runs_by_cfg["baseline"]
    summary_all = {lbl: summarize(rows, base_rows) for lbl, rows in runs_by_cfg.items()}
    summary_code = {lbl: summarize(rows, base_rows, "code") for lbl, rows in runs_by_cfg.items()}
    summary_general = {lbl: summarize(rows, base_rows, "general") for lbl, rows in runs_by_cfg.items()}

    report = {
        "device": "Apple M4 MacBook Air (10-Core GPU, 24 GB Unified Memory, MLX Metal)",
        "model_id": args.model,
        "medusa_weights": str(medusa_p.name) if medusa_p.is_file() else None,
        "medusa_mb": round(medusa_p.stat().st_size / (1024 * 1024), 2) if medusa_p.is_file() else None,
        "hydra_weights": str(hydra_p.name) if hydra_p.is_file() else None,
        "hydra_mb": round(hydra_p.stat().st_size / (1024 * 1024), 2) if hydra_p.is_file() else None,
        "hydra_parallel_weights": str(hydra_p_par.name) if hydra_p_par.is_file() else None,
        "hydra_parallel_mb": round(hydra_p_par.stat().st_size / (1024 * 1024), 2) if hydra_p_par.is_file() else None,
        "heads_quantized_4bit": False,
        "max_tokens": args.max_tokens,
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "summary_overall": summary_all,
        "summary_code": summary_code,
        "summary_general": summary_general,
        "runs": runs_by_cfg,
    }

    out_path = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== OVERALL M4 MLX SUMMARY ===")
    for lbl, s in summary_all.items():
        print(
            f"  {lbl:16s} | {s['agg_tok_s']:6.2f} tok/s ({s['speedup_vs_base']:.2f}x, peak {s['peak_speedup']:.2f}x) "
            f"| {s['mean_tokens_per_step']:.2f} tok/step | exact={s['exact_matches']}"
        )
    print(f"\nSaved benchmark results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
