#!/usr/bin/env python3
"""FastAPI live split-screen demo & benchmark dashboard for TokenBoost (Apple Silicon MLX).

Run locally:
    .venv/bin/uvicorn token_boost.web_app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATIC_DIR = Path(__file__).resolve().parent / "static"
CHARTS_DIR = ROOT / "docs" / "charts"
RESULTS_DIR = ROOT / "results"
WEIGHTS_DIR = ROOT / "weights"

PRESET_PROMPTS: list[dict[str, str]] = [
    {
        "id": "py_token_bucket",
        "label": "Python Rate Limiter",
        "domain": "Code",
        "prompt": (
            "Implement a thread-safe Python `TokenBucket` rate limiter class with `rate`, "
            "`capacity`, `allow(cost=1.0)`, and `wait_time(cost=1.0)` using `time.monotonic` "
            "and `threading.Lock`."
        ),
    },
    {
        "id": "fastapi_crud",
        "label": "FastAPI Job Router",
        "domain": "Code",
        "prompt": (
            "Write a FastAPI router with Pydantic v2 models for managing background jobs: "
            "`POST /jobs`, `GET /jobs/{job_id}`, and `DELETE /jobs/{job_id}` using an "
            "in-memory dict store and proper 404/409 HTTPException responses."
        ),
    },
    {
        "id": "sql_window",
        "label": "PostgreSQL Window CTE",
        "domain": "SQL",
        "prompt": (
            "Write a PostgreSQL query using CTEs and window functions to compute each "
            "customer_id's 30-day total spend, rolling 3-order average, and rank within "
            "their country by 30-day spend."
        ),
    },
    {
        "id": "explain_spec",
        "label": "Speculative Decoding",
        "domain": "Tech",
        "prompt": (
            "In 6 concise bullet points, explain why local LLM generation on Apple Silicon "
            "is memory-bandwidth bound and how speculative decoding guarantees mathematically "
            "identical outputs."
        ),
    },
    {
        "id": "study_plan",
        "label": "5-Day Study Plan",
        "domain": "General",
        "prompt": (
            "Create a structured 5-day study plan for a student preparing for a Pre-Calculus "
            "exam covering trigonometry identities, polar coordinates, and vectors."
        ),
    },
    {
        "id": "scifi_story",
        "label": "Lunar Relay Story",
        "domain": "Creative",
        "prompt": (
            "Write a vivid 120-word micro-story about an engineer on a quiet lunar relay "
            "station who notices a repeating pattern hidden inside cosmic background noise."
        ),
    },
]

app = FastAPI(title="TokenBoost — Multi-Token LLM Speed Booster", version="1.0.0")
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if CHARTS_DIR.is_dir():
    app.mount("/charts", StaticFiles(directory=str(CHARTS_DIR)), name="charts")

_ENGINE_LOCK = threading.Lock()
_ENGINE: Any = None


def _get_engine() -> Any:
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    from token_boost.mlx_engine import (
        DEFAULT_MLX_MODEL,
        MLXHydraHeads,
        MLXHydraParallelHeads,
        MLXMedusaHeads,
        TokenBoostEngine,
    )

    medusa_v2 = WEIGHTS_DIR / "medusa_qwen25_3b_v2.safetensors"
    medusa_v1 = WEIGHTS_DIR / "medusa_qwen25_3b.safetensors"
    medusa_path = medusa_v2 if medusa_v2.is_file() else medusa_v1
    hydra_path = WEIGHTS_DIR / "hydra_qwen25_3b.safetensors"
    hydra_p_path = WEIGHTS_DIR / "hydra_parallel_qwen25_3b_v2.safetensors"

    eng = TokenBoostEngine(
        model_id=os.environ.get("TOKEN_BOOST_MLX_MODEL", DEFAULT_MLX_MODEL),
        medusa_path=medusa_path if medusa_path.is_file() else None,
        hydra_path=hydra_path if hydra_path.is_file() else None,
        hydra_parallel_path=hydra_p_path if hydra_p_path.is_file() else None,
        quantize_heads_4bit=False,
    )
    if eng.medusa is None:
        eng.medusa = MLXMedusaHeads.zero_init(eng.hidden_size)
    if eng.hydra is None:
        eng.hydra = MLXHydraHeads.zero_init(eng.hidden_size)
    if eng.hydra_parallel is None:
        eng.hydra_parallel = MLXHydraParallelHeads.zero_init(eng.hidden_size)
    _ENGINE = eng
    return _ENGINE


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@app.get("/", response_class=HTMLResponse)
def index() -> Any:
    html_file = STATIC_DIR / "index.html"
    if not html_file.is_file():
        return HTMLResponse("<h1>TokenBoost UI missing static/index.html</h1>", status_code=500)
    return FileResponse(str(html_file))


@app.get("/api/health")
def health() -> dict[str, Any]:
    medusa_v2 = WEIGHTS_DIR / "medusa_qwen25_3b_v2.safetensors"
    medusa_v1 = WEIGHTS_DIR / "medusa_qwen25_3b.safetensors"
    medusa_path = medusa_v2 if medusa_v2.is_file() else medusa_v1
    hydra_path = WEIGHTS_DIR / "hydra_qwen25_3b.safetensors"
    hydra_p_path = WEIGHTS_DIR / "hydra_parallel_qwen25_3b_v2.safetensors"
    return {
        "status": "ok",
        "model_loaded": _ENGINE is not None,
        "medusa_trained_weights": medusa_path.is_file(),
        "medusa_mb": round(medusa_path.stat().st_size / (1024 * 1024), 2) if medusa_path.is_file() else None,
        "hydra_trained_weights": hydra_path.is_file(),
        "hydra_mb": round(hydra_path.stat().st_size / (1024 * 1024), 2) if hydra_path.is_file() else None,
        "hydra_parallel_trained_weights": hydra_p_path.is_file(),
        "hydra_parallel_mb": round(hydra_p_path.stat().st_size / (1024 * 1024), 2) if hydra_p_path.is_file() else None,
        "has_m4_mlx_benchmark": (RESULTS_DIR / "m4_mlx_benchmark.json").is_file(),
        "has_colab_train_metrics": (RESULTS_DIR / "colab_3b_train_metrics.json").is_file(),
        "has_colab_v2_train_metrics": (RESULTS_DIR / "colab_v2_train_metrics.json").is_file(),
        "has_m4_llamacpp_benchmark": (RESULTS_DIR / "m4_speculative_results.json").is_file(),
    }


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    return {"presets": PRESET_PROMPTS}


@app.get("/api/benchmarks")
def benchmarks() -> dict[str, Any]:
    return {
        "t4_3b": _load_json_if_exists(RESULTS_DIR / "t4_3b_benchmark.json"),
        "m4_mlx": _load_json_if_exists(RESULTS_DIR / "m4_mlx_benchmark.json"),
        "colab_3b_train": _load_json_if_exists(RESULTS_DIR / "colab_3b_train_metrics.json"),
        "colab_v2_train": _load_json_if_exists(RESULTS_DIR / "colab_v2_train_metrics.json"),
        "m4_llamacpp": _load_json_if_exists(RESULTS_DIR / "m4_speculative_results.json"),
        "colab_1_5b_proto": _load_json_if_exists(RESULTS_DIR / "colab_medusa_results.json"),
    }


def _sse_pack(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/api/race")
async def stream_race(
    prompt: str = Query(..., min_length=2, max_length=2000),
    boost_mode: str = Query("hydra-parallel-adaptive"),
    num_drafts: int = Query(3, ge=1, le=4),
    max_tokens: int = Query(128, ge=16, le=320),
) -> StreamingResponse:
    allowed_modes = {
        "hydra-parallel-adaptive",
        "hydra-parallel-chain",
        "hydra-parallel-tree",
        "medusa-adaptive",
        "medusa-chain",
        "medusa-tree",
        "hydra-chain",
        "hydra-tree",
    }
    if boost_mode not in allowed_modes:
        raise HTTPException(status_code=400, detail=f"boost_mode must be one of {sorted(allowed_modes)}")

    async def event_stream() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker() -> None:
            def emit(msg: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, msg)

            try:
                emit({"event": "status", "message": "Loading Qwen2.5-3B-4bit + custom heads on Apple M4 Metal..."})
                with _ENGINE_LOCK:
                    eng = _get_engine()

                    # Run 1: Baseline (1 token/step, uncontended Metal GPU)
                    emit({"event": "phase", "phase": "baseline", "message": "Running Baseline (1 token/step)..."})
                    base_gen = eng.stream_generate(prompt, mode="baseline", max_new_tokens=max_tokens)
                    base_res = None
                    while True:
                        try:
                            ev = next(base_gen)
                            ev["lane"] = "baseline"
                            emit(ev)
                        except StopIteration as stop:
                            base_res = stop.value
                            break
                    emit({"event": "lane_done", "lane": "baseline", "result": base_res.summary_dict()})

                    # Run 2: TokenBoost (multi-token verification, uncontended Metal GPU)
                    emit({"event": "phase", "phase": "boosted", "message": f"Running TokenBoost ({boost_mode})..."})
                    boost_gen = eng.stream_generate(
                        prompt,
                        mode=boost_mode,
                        max_new_tokens=max_tokens,
                        num_drafts=num_drafts,
                    )
                    boost_res = None
                    while True:
                        try:
                            ev = next(boost_gen)
                            ev["lane"] = "boosted"
                            emit(ev)
                        except StopIteration as stop:
                            boost_res = stop.value
                            break
                    emit({"event": "lane_done", "lane": "boosted", "result": boost_res.summary_dict()})

                    # Cryptographic exactness & speedup summary
                    exact = base_res.tokens == boost_res.tokens
                    same_toks = sum(1 for a, b in zip(base_res.tokens, boost_res.tokens) if a == b)
                    match_pct = round(100.0 * same_toks / max(len(base_res.tokens), 1), 2)
                    speedup = round(boost_res.tok_s / max(base_res.tok_s, 1e-6), 3)
                    emit(
                        {
                            "event": "race_complete",
                            "exact_match": exact,
                            "token_match_pct": match_pct,
                            "speedup": speedup,
                            "baseline_tok_s": base_res.tok_s,
                            "boosted_tok_s": boost_res.tok_s,
                            "tokens_per_step": boost_res.tokens_per_step,
                            "draft_accept_rate": boost_res.draft_accept_rate,
                            "baseline_sha256": base_res.sha256_tokens,
                            "boosted_sha256": boost_res.sha256_tokens,
                        }
                    )
            except Exception as exc:
                emit({"event": "error", "message": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            item = await queue.get()
            if item is None:
                break
            yield _sse_pack(item)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
