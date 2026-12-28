#!/usr/bin/env python3
"""Local M4 Metal speculative decoding benchmark harness using Homebrew llama.cpp.

Reuses locally installed Ollama GGUF blobs directly (0 extra disk space) and compares:
  1. Target model alone (baseline 1-token decoding)
  2. Target + ngram-cache (zero-weight lookup drafting)
  3. Target + off-the-shelf tiny draft model (draft-simple)

Verifies greedy (--temp 0) output equivalence against the target-only baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from token_boost.ollama_blobs import resolve_ollama_gguf
from token_boost.prompts import BENCHMARK_PROMPTS, BenchPrompt, format_chatml

LLAMA_BIN_DIR = Path("/opt/homebrew/opt/llama.cpp/bin")
LLAMA_SPEC_SIMPLE = LLAMA_BIN_DIR / "llama-speculative-simple"
LLAMA_COMPLETION = LLAMA_BIN_DIR / "llama-completion"


@dataclass
class RunMetrics:
    prompt_id: str
    category: str
    mode: str
    target_model: str
    draft_model: str | None
    n_max_draft: int | None
    n_decoded: int
    wall_s: float
    reported_tok_s: float | None
    n_drafted: int | None
    n_accepted: int | None
    accept_rate_pct: float | None
    tokens_per_step: float | None
    output_text: str
    exact_match_vs_baseline: bool | None = None
    common_prefix_ratio: float | None = None


_RE_DECODED = re.compile(
    r"decoded\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+seconds,\s+speed:\s+([0-9.]+)\s+t/s"
)
_RE_EVAL_TIME = re.compile(
    r"eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?([0-9.]+)\s*tokens per second"
)
_RE_N_DRAFTED = re.compile(r"n_drafted\s*=\s*(\d+)")
_RE_N_ACCEPT = re.compile(r"n_accept\s*=\s*(\d+)")
_RE_ACCEPT_PCT = re.compile(r"accept\s*=\s*([0-9.]+)%")
_RE_DRAFT_N_STEPS = re.compile(r"n_draft\s*=\s*(\d+)")


def parse_llama_metrics(stderr_text: str) -> dict[str, Any]:
    """Parse tok/s and speculative acceptance stats from llama.cpp stderr output."""
    out: dict[str, Any] = {
        "n_decoded": None,
        "decode_s": None,
        "reported_tok_s": None,
        "n_drafted": None,
        "n_accepted": None,
        "accept_rate_pct": None,
        "tokens_per_step": None,
    }

    m_dec = _RE_DECODED.search(stderr_text)
    if m_dec:
        out["n_decoded"] = int(m_dec.group(1))
        out["decode_s"] = float(m_dec.group(2))
        out["reported_tok_s"] = float(m_dec.group(3))

    # Fallback / supplement from llama_perf_context_print eval time
    eval_matches = _RE_EVAL_TIME.findall(stderr_text)
    if eval_matches and out["reported_tok_s"] is None:
        # Take the last non-prompt eval time (target generation)
        _, n_runs, tps = eval_matches[-1]
        out["n_decoded"] = out["n_decoded"] or int(n_runs)
        out["reported_tok_s"] = float(tps)

    m_drf = _RE_N_DRAFTED.search(stderr_text)
    m_acc = _RE_N_ACCEPT.search(stderr_text)
    m_pct = _RE_ACCEPT_PCT.search(stderr_text)
    if m_drf:
        out["n_drafted"] = int(m_drf.group(1))
    if m_acc:
        out["n_accepted"] = int(m_acc.group(1))
    if m_pct:
        out["accept_rate_pct"] = float(m_pct.group(1))
    elif out["n_drafted"] and out["n_accepted"] is not None:
        out["accept_rate_pct"] = round(100.0 * out["n_accepted"] / max(out["n_drafted"], 1), 2)

    # Approximate target verification steps: each step emits 1 guaranteed token + accepted drafts,
    # so n_steps = n_decoded - n_accepted (when n_decoded > n_accepted).
    if out["n_decoded"] and out["n_accepted"] is not None:
        steps = max(out["n_decoded"] - out["n_accepted"], 1)
        out["tokens_per_step"] = round(out["n_decoded"] / steps, 3)

    return out


def compute_text_match(ref: str, cand: str) -> tuple[bool, float]:
    """Compare generated text against baseline output."""
    ref_s = ref.strip()
    cand_s = cand.strip()
    if ref_s == cand_s:
        return True, 1.0
    prefix = 0
    for a, b in zip(ref_s, cand_s):
        if a == b:
            prefix += 1
        else:
            break
    denom = max(len(ref_s), len(cand_s), 1)
    return False, round(prefix / denom, 4)


def strip_prompt_echo(stdout_text: str, formatted_prompt: str) -> str:
    """Strip echoed prompt prefix produced by llama-speculative-simple."""
    if stdout_text.startswith(formatted_prompt):
        return stdout_text[len(formatted_prompt):]
    # Fallback: locate the assistant header marker
    marker = "<|im_start|>assistant\n<think>\n</think>\n"
    if marker in stdout_text:
        return stdout_text.split(marker, 1)[1]
    marker2 = "<|im_start|>assistant\n"
    if marker2 in stdout_text:
        return stdout_text.split(marker2, 1)[1]
    return stdout_text


def run_single_prompt(
    *,
    prompt: BenchPrompt,
    target_ref: str,
    target_gguf: Path,
    mode: str,
    draft_ref: str | None = None,
    draft_gguf: Path | None = None,
    n_predict: int = 160,
    n_max_draft: int = 5,
    ctx_size: int = 2048,
    disable_qwen3_think: bool = False,
) -> RunMetrics:
    formatted = format_chatml(
        prompt.user_prompt,
        disable_qwen3_think=disable_qwen3_think,
    )

    if mode == "baseline":
        cmd = [
            str(LLAMA_COMPLETION),
            "-m", str(target_gguf),
            "-ngl", "99",
            "-c", str(ctx_size),
            "-n", str(n_predict),
            "--temp", "0",
            "--seed", "42",
            "--no-display-prompt",
            "-no-cnv",
            "-p", formatted,
        ]
    elif mode == "ngram-cache":
        cmd = [
            str(LLAMA_SPEC_SIMPLE),
            "-m", str(target_gguf),
            "-ngl", "99",
            "-c", str(ctx_size),
            "-n", str(n_predict),
            "--spec-type", "ngram-cache",
            "--temp", "0",
            "--seed", "42",
            "-p", formatted,
        ]
    elif mode == "draft-simple":
        if draft_gguf is None:
            raise ValueError("draft_gguf is required for draft-simple mode")
        cmd = [
            str(LLAMA_SPEC_SIMPLE),
            "-m", str(target_gguf),
            "-md", str(draft_gguf),
            "--spec-type", "draft-simple",
            "-ngl", "99",
            "-ngld", "99",
            "-c", str(ctx_size),
            "-n", str(n_predict),
            "--spec-draft-n-max", str(n_max_draft),
            "--temp", "0",
            "--seed", "42",
            "-p", formatted,
        ]
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        err_tail = "\n".join(proc.stderr.splitlines()[-25:])
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}) for {target_ref} [{mode}] on {prompt.id}:\n{err_tail}"
        )

    parsed = parse_llama_metrics(proc.stderr)
    gen_text = proc.stdout if mode == "baseline" else strip_prompt_echo(proc.stdout, formatted)
    return RunMetrics(
        prompt_id=prompt.id,
        category=prompt.category,
        mode=mode,
        target_model=target_ref,
        draft_model=draft_ref,
        n_max_draft=n_max_draft if mode == "draft-simple" else None,
        n_decoded=parsed["n_decoded"] or 0,
        wall_s=round(wall_s, 3),
        reported_tok_s=parsed["reported_tok_s"],
        n_drafted=parsed["n_drafted"],
        n_accepted=parsed["n_accepted"],
        accept_rate_pct=parsed["accept_rate_pct"],
        tokens_per_step=parsed["tokens_per_step"],
        output_text=gen_text,
    )


def summarize_mode(runs: list[RunMetrics], base_tok_s: float) -> dict[str, Any]:
    valid_tps = [r.reported_tok_s for r in runs if r.reported_tok_s is not None]
    mean_tok_s = sum(valid_tps) / max(len(valid_tps), 1)
    acc_rates = [r.accept_rate_pct for r in runs if r.accept_rate_pct is not None]
    tps_steps = [r.tokens_per_step for r in runs if r.tokens_per_step is not None]
    exact_matches = [r.exact_match_vs_baseline for r in runs if r.exact_match_vs_baseline is not None]
    prefix_ratios = [r.common_prefix_ratio for r in runs if r.common_prefix_ratio is not None]

    return {
        "prompts": len(runs),
        "mean_tok_s": round(mean_tok_s, 2),
        "speedup_vs_base": round(mean_tok_s / max(base_tok_s, 1e-6), 3),
        "mean_accept_rate_pct": round(sum(acc_rates) / len(acc_rates), 2) if acc_rates else None,
        "mean_tokens_per_step": round(sum(tps_steps) / len(tps_steps), 3) if tps_steps else 1.0,
        "exact_matches": f"{sum(1 for x in exact_matches if x)}/{len(exact_matches)}" if exact_matches else "N/A",
        "mean_prefix_ratio": round(sum(prefix_ratios) / len(prefix_ratios), 4) if prefix_ratios else 1.0,
    }


def benchmark_pair(
    *,
    target_ref: str,
    draft_refs: list[str],
    prompts: Sequence[BenchPrompt],
    n_predict: int,
    n_max_draft: int,
    include_ngram: bool,
    disable_qwen3_think: bool,
) -> dict[str, Any]:
    target_blob = resolve_ollama_gguf(target_ref)
    print(
        f"\n=== Target: {target_ref} ({target_blob.size_gb:.2f} GB) | {len(prompts)} prompts | n_predict={n_predict} ===",
        flush=True,
    )

    baseline_runs: list[RunMetrics] = []
    for p in prompts:
        r = run_single_prompt(
            prompt=p,
            target_ref=target_ref,
            target_gguf=target_blob.blob_path,
            mode="baseline",
            n_predict=n_predict,
            disable_qwen3_think=disable_qwen3_think,
        )
        baseline_runs.append(r)
        print(f"  [baseline]     {p.id:22s} | {r.reported_tok_s or 0:6.2f} tok/s | {r.n_decoded} tok", flush=True)

    base_map = {r.prompt_id: r for r in baseline_runs}
    base_tps = [r.reported_tok_s for r in baseline_runs if r.reported_tok_s]
    base_mean_tok_s = sum(base_tps) / max(len(base_tps), 1)

    modes_out: dict[str, Any] = {
        "baseline": {
            "summary": summarize_mode(baseline_runs, base_mean_tok_s),
            "runs": [{k: v for k, v in asdict(r).items() if k != "output_text"} for r in baseline_runs],
        }
    }

    if include_ngram:
        ngram_runs: list[RunMetrics] = []
        for p in prompts:
            r = run_single_prompt(
                prompt=p,
                target_ref=target_ref,
                target_gguf=target_blob.blob_path,
                mode="ngram-cache",
                n_predict=n_predict,
                disable_qwen3_think=disable_qwen3_think,
            )
            exact, ratio = compute_text_match(base_map[p.id].output_text, r.output_text)
            r.exact_match_vs_baseline = exact
            r.common_prefix_ratio = ratio
            ngram_runs.append(r)
            print(
                f"  [ngram-cache]  {p.id:22s} | {r.reported_tok_s or 0:6.2f} tok/s "
                f"| acc={r.accept_rate_pct or 0:5.1f}% | tok/step={r.tokens_per_step or 1:.2f} | exact={exact}",
                flush=True,
            )
        modes_out["ngram-cache"] = {
            "summary": summarize_mode(ngram_runs, base_mean_tok_s),
            "runs": [{k: v for k, v in asdict(r).items() if k != "output_text"} for r in ngram_runs],
        }

    for draft_ref in draft_refs:
        draft_blob = resolve_ollama_gguf(draft_ref)
        label = f"draft:{draft_ref}:k{n_max_draft}"
        print(f"  -- Draft: {draft_ref} ({draft_blob.size_gb:.2f} GB, n_max={n_max_draft}) --", flush=True)
        draft_runs: list[RunMetrics] = []
        for p in prompts:
            r = run_single_prompt(
                prompt=p,
                target_ref=target_ref,
                target_gguf=target_blob.blob_path,
                mode="draft-simple",
                draft_ref=draft_ref,
                draft_gguf=draft_blob.blob_path,
                n_predict=n_predict,
                n_max_draft=n_max_draft,
                disable_qwen3_think=disable_qwen3_think,
            )
            exact, ratio = compute_text_match(base_map[p.id].output_text, r.output_text)
            r.exact_match_vs_baseline = exact
            r.common_prefix_ratio = ratio
            draft_runs.append(r)
            print(
                f"  [{draft_ref:18s}] {p.id:22s} | {r.reported_tok_s or 0:6.2f} tok/s "
                f"| acc={r.accept_rate_pct or 0:5.1f}% | tok/step={r.tokens_per_step or 1:.2f} | exact={exact}",
                flush=True,
            )
        modes_out[label] = {
            "draft_model": draft_ref,
            "draft_size_gb": round(draft_blob.size_gb, 3),
            "summary": summarize_mode(draft_runs, base_mean_tok_s),
            "runs": [{k: v for k, v in asdict(r).items() if k != "output_text"} for r in draft_runs],
        }

    return {
        "target_model": target_ref,
        "target_size_gb": round(target_blob.size_gb, 3),
        "n_predict": n_predict,
        "modes": modes_out,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark llama.cpp speculative decoding on Apple Silicon Metal.")
    parser.add_argument("--n-predict", type=int, default=160, help="Tokens to generate per prompt (default: 160)")
    parser.add_argument("--n-max-draft", type=int, default=5, help="Draft lookahead tokens (default: 5)")
    parser.add_argument("--max-prompts", type=int, default=8, help="Number of benchmark prompts (default: 8)")
    parser.add_argument("--out", default="results/m4_speculative_results.json", help="Output JSON path")
    args = parser.parse_args(argv)

    prompts = BENCHMARK_PROMPTS[: args.max_prompts]
    t0 = time.perf_counter()

    results = {
        "device": "M4 MacBook Air (24 GB Unified Memory, Apple Silicon Metal)",
        "llama_cpp_bin": str(LLAMA_SPEC_SIMPLE),
        "n_predict": args.n_predict,
        "n_max_draft": args.n_max_draft,
        "prompt_ids": [p.id for p in prompts],
        "pairs": [
            benchmark_pair(
                target_ref="qwen3:8b",
                draft_refs=["qwen3:0.6b"],
                prompts=prompts,
                n_predict=args.n_predict,
                n_max_draft=args.n_max_draft,
                include_ngram=True,
                disable_qwen3_think=True,
            ),
            benchmark_pair(
                target_ref="qwen2.5-coder:14b",
                draft_refs=["qwen2.5-coder:1.5b", "pebble:1.5b"],
                prompts=prompts,
                n_predict=args.n_predict,
                n_max_draft=args.n_max_draft,
                include_ngram=True,
                disable_qwen3_think=False,
            ),
        ],
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved M4 speculative benchmark results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
