#!/usr/bin/env python3
"""Interactive Terminal Visual Benchmark for TokenBoost (Apple Silicon MLX).

Streams Baseline (1 token/step) vs. Hydra-Parallel Multi-Token Verification live in
your terminal with color-coded multi-token bursts, an ASCII speedup bar chart, and
cryptographic SHA-256 exactness proof.

Usage:
    .venv/bin/python scripts/visual_bench.py
    .venv/bin/python scripts/visual_bench.py --mode hydra-parallel-chain --drafts 2 --max-tokens 120
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from token_boost.mlx_engine import TokenBoostEngine

DEFAULT_PROMPT = (
    "Write a concise Python function `is_palindrome(text: str) -> bool` that ignores "
    "spaces, punctuation, and case, plus 3 short assert tests."
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live visual terminal race for TokenBoost on M4 Metal.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--mode", default="hydra-parallel-chain")
    parser.add_argument("--drafts", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]TokenBoost[/bold cyan] — Live Multi-Token Burst Visualizer on Apple Silicon MLX\n"
            "[dim]Legend: [white]Base t+1[/white] · [bold green]Accepted Draft +1[/bold green] · "
            "[bold cyan]Accepted Draft +2[/bold cyan] · [bold magenta]Accepted Draft +3[/bold magenta][/dim]",
            border_style="cyan",
        )
    )

    weights_dir = ROOT / "weights"
    medusa_p = weights_dir / "medusa_qwen25_3b_v2.safetensors"
    hydra_p = weights_dir / "hydra_parallel_qwen25_3b_v2.safetensors"
    if not hydra_p.is_file():
        console.print("[red]Missing trained weights in weights/. Run scripts/run_colab_v2.py or download v1.0.0 release.[/red]")
        return 1

    with console.status("[cyan]Loading Qwen2.5-3B-Instruct-4bit + Hydra-Parallel V2 on M4 Metal...[/cyan]"):
        eng = TokenBoostEngine(
            medusa_path=medusa_p if medusa_p.is_file() else None,
            hydra_parallel_path=hydra_p,
            quantize_heads_4bit=False,
        )
        # Brief Metal warmup so clocks are awake
        _ = eng.generate("hi", mode="baseline", max_new_tokens=16)
        _ = eng.generate("hi", mode=args.mode, max_new_tokens=16, num_drafts=args.drafts)

    console.print(f"\n[bold]Prompt:[/bold] {args.prompt}\n")

    # 1. Baseline run
    console.print("[bold yellow]▶ Lane 1: Baseline (1 token / GPU sweep)[/bold yellow]")
    base_text = Text()
    base_gen = eng.stream_generate(args.prompt, mode="baseline", max_new_tokens=args.max_tokens)
    base_res = None
    while True:
        try:
            ev = next(base_gen)
            base_text.append(ev["base_text"], style="white")
        except StopIteration as stop:
            base_res = stop.value
            break
    console.print(Panel(base_text, title=f"Baseline · {base_res.tok_s} tok/s · {base_res.steps} GPU sweeps", border_style="yellow"))

    # 2. TokenBoost multi-token burst run
    console.print(f"\n[bold green]▶ Lane 2: TokenBoost ({args.mode}, k={args.drafts} heads)[/bold green]")
    boost_text = Text()
    burst_counts: list[int] = []
    draft_styles = ["bold green", "bold cyan", "bold magenta", "bold yellow"]
    boost_gen = eng.stream_generate(args.prompt, mode=args.mode, max_new_tokens=args.max_tokens, num_drafts=args.drafts)
    boost_res = None
    while True:
        try:
            ev = next(boost_gen)
            boost_text.append(ev["base_text"], style="white")
            for idx, piece in enumerate(ev["draft_texts"]):
                boost_text.append(piece, style=draft_styles[min(idx, len(draft_styles) - 1)])
            burst_counts.append(1 + len(ev["accepted_drafts"]))
        except StopIteration as stop:
            boost_res = stop.value
            break

    console.print(
        Panel(
            boost_text,
            title=f"TokenBoost ({args.mode}) · {boost_res.tok_s} tok/s · {boost_res.steps} GPU sweeps ({boost_res.tokens_per_step:.2f} tok/step)",
            border_style="green",
        )
    )

    # Burst histogram + summary table
    speedup = boost_res.tok_s / max(base_res.tok_s, 1e-6)
    exact = base_res.tokens == boost_res.tokens
    burst_glyphs = "".join(
        "[dim]▁[/dim]" if c == 1 else ("[green]▄[/green]" if c == 2 else ("[cyan]▆[/cyan]" if c == 3 else "[magenta]█[/magenta]"))
        for c in burst_counts
    )

    table = Table(title="Live M4 Metal Race Scorecard", border_style="bright_blue")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline (1-tok)", justify="right")
    table.add_column(f"TokenBoost ({args.mode})", justify="right", style="bold green")
    table.add_row("Throughput", f"{base_res.tok_s:.2f} tok/s", f"{boost_res.tok_s:.2f} tok/s ({speedup:.2f}×)")
    table.add_row("GPU Sweeps Needed", str(base_res.steps), f"{boost_res.steps} ({base_res.steps - boost_res.steps} saved!)")
    table.add_row("Tokens / GPU Sweep", "1.00", f"{boost_res.tokens_per_step:.2f}")
    table.add_row("Exact SHA-256 Match", base_res.sha256_tokens[:16], f"{boost_res.sha256_tokens[:16]} ({'100% EXACT ✓' if exact else 'DIFF'})")
    console.print("\n", table)
    console.print(f"[bold]Per-Step Burst Timeline[/bold] (each bar = 1 GPU pass, taller = more tokens accepted):\n{burst_glyphs}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
