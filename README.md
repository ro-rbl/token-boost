# TokenBoost — Custom Multi-Token Heads (Medusa & Hydra-Parallel) + 4D Tree Attention for Local LLMs

**TokenBoost** accelerates local large language models (`Qwen2.5-3B-Instruct`) with **100% mathematically equivalent greedy outputs**—no external draft model, zero transformer attention layers in the draft heads, and cryptographic SHA-256 token-stream verification built right into a live Apple Silicon MLX split-screen demo.

Built for **Syntax Hacks 2026** by `ro-rbl`.

![TokenBoost Desktop UI](docs/screenshots/desktop_1280.png)

## How It Works (Visual Diagram)

![How TokenBoost Multi-Token Burst Verification Works](docs/charts/how_it_works_burst.svg)

---

## Why TokenBoost Exists

Local LLM generation is **memory-bandwidth bound**: every single token forces your GPU to stream gigabytes of model weights out of RAM just to produce one token, leaving most GPU math units idle.

We started by benchmarking off-the-shelf speculative decoding (`llama.cpp` build 11146) on a 24 GB M4 MacBook Air and uncovered a real hardware bottleneck:
- Off-the-shelf tiny draft models (`qwen3:0.6b`, `qwen2.5-coder:1.5b`) still have **28 transformer layers**—drafting 5 tokens triggers **140 sequential Metal sweeps**, making `qwen3:8b + 0.6b` run **slower** (`0.73x–0.78x`) even at 48% acceptance.
- Even on a 1.5B target on Tesla T4, a 942 MB `0.5B` draft achieved 74.7% acceptance (`3.97 tok/step`) yet ran **slower (`0.81x`)** because of draft-model overhead.

**TokenBoost's solution:** Train lightweight, **zero-attention** multi-token prediction heads directly on the frozen target model's hidden states via self-distillation, sharing the frozen `embed_tokens` / `lm_head`:
1. **Medusa V2 (64.1 MB fp16):** 4 parallel 2-layer residual MLP heads predicting `t+2, t+3, t+4, t+5` from `h_t` in **1 single batched `lm_head` matmul**.
2. **Hydra-Parallel V2 (76.1 MB fp16 — our hardware-aware design):** Fuses `h_t` with the **already-known guaranteed token embedding `embed(t+1)`** through a shared bottleneck trunk, then predicts `t+2..t+5` in **1 single batched `lm_head` matmul** (eliminating the 3x serial `lm_head` penalty we measured at `6.52 ms` vs. `2.80 ms` on Apple Silicon Metal!).
3. **Logit-Margin Confidence-Gated Adaptive Drafting:** Uses a `0.1 ms` `fp16` top-2 logit margin gate (after profiling caught a `16.7 ms` `float32 logsumexp` regression!) to dynamically adjust draft length `k ∈ {0..4}` on high-entropy creative text.
4. **Custom 10-Node 4D Causal Tree Attention + Per-Node RoPE in Pure MLX:** Evaluates branching top-k candidate trees in one Metal forward pass with KV-cache gather/compaction (`RoPE` max diff vs. native `mlx-lm`: `0.00195`).

---

## Verified Benchmark Results

All benchmarks evaluate the exact same **12 held-out prompts** (6 unseen coding/SQL/FastAPI prompts + 6 unseen general/math/writing prompts) at greedy decoding (`temp=0`).

### 1. Colab T4 Self-Distillation Training (`Qwen2.5-3B-Instruct`, 172,166 train / 8,957 val tokens)

| Architecture | Checkpoint Size | Val Top-1 (`t+2 / t+3 / t+4 / t+5`) | Val Top-5 (`t+2 / t+3 / t+4 / t+5`) | Expected `tok/step` |
|---|---:|---|---|---:|
| Untrained Medusa (floor) | 64.1 MB | 1.9% / 1.8% / 2.7% / — | 15.5% / 7.2% / 8.9% / — | 1.02 |
| **Medusa V2** (4 parallel heads) | 64.1 MB | 48.6% / 33.3% / 25.6% / 19.5% | 68.9% / 51.2% / 42.0% / 34.7% | 2.015 |
| **Hydra-Parallel V2** (`t+1` cond, 1x `lm_head`) | **76.1 MB** | **53.1% / 36.2% / 27.7% / 20.8%** | **72.3% / 53.1% / 43.5% / 35.7%** | **2.129** |

### 2. NVIDIA Tesla T4 Wall-Clock Speedup (`Qwen2.5-3B-Instruct`, fp16 + SDPA, 60/60 = 100% Exact Match)

| Mode | Overall `tok/s` (12 prompts) | Coding `tok/s` (6 prompts) | General `tok/s` (6 prompts) | Peak Speedup | Mean `tok/step` | Exact Match |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (1 tok/step) | 22.60 (1.00x) | 22.48 (1.00x) | 22.74 (1.00x) | 1.00x | 1.00 | 12/12 |
| Medusa V2 (`k=3`) | 24.61 (1.09x) | 26.44 (1.18x) | 22.90 (1.01x) | 1.36x | 1.39 | **12/12 (100%)** |
| **Hydra-Parallel V2 (`k=3`)** | **26.27 (1.16x)** | **28.25 (1.26x)** | **24.42 (1.07x)** | **1.42x** | 1.49 | **12/12 (100%)** |
| **Hydra-Parallel V2 (`k=4`)** | **26.45 (1.17x)** | **28.80 (1.28x)** | **24.30 (1.07x)** | **1.41x** | **1.50** | **12/12 (100%)** |

*(Top coding prompts on T4: `py_token_bucket` **1.42x**, `pytest_suite` **1.41x**, `bugfix_intervals` **1.34x**, `py_lru_ttl` **1.30x**, `math_probability` **1.29x**, `product_checklist` **1.28x**—every single one verified 100.0% bit-exact.)*

![NVIDIA Tesla T4 12-Prompt Speedup Chart](docs/charts/t4_speedup_chart.svg)

### 3. Apple M4 MacBook Air (MLX Metal, `Qwen2.5-3B-Instruct-4bit`)
![Apple Silicon M4 Hardware Discovery](docs/charts/m4_hardware_discovery.svg)
- **Live Split-Screen Demo (`is_palindrome`, `hydra-parallel-chain k=2`):** **`43.7 -> 66.64 tok/s` (`1.525x` speedup, `2.087 tok/step`, identical SHA-256 `71e170a96abec24a...`)**!
- **Cool M4 Air coding prompts:** `py_token_bucket` **`59.9 tok/s` (`1.26x`, 100% exact)**; `fastapi_crud` **`62.1 tok/s` (`1.30x`, 100% exact)** with adaptive gating.
- **M4 Sub-Millisecond Micro-Profile Findings:**
  - `target 1-tok`: `20.99 ms` | `2-tok`: `22.39 ms` (`1.07x`) | `3-tok`: `23.32 ms` (`1.11x`) | `4-tok`: `26.71 ms` (`1.27x`).
  - `Medusa 3-head` (1x `lm_head`): `2.80 ms` vs. `Hydra-Sequential` (3x `lm_head`): `6.52 ms` — directly motivating our `Hydra-Parallel` design.
  - Sustained 8-minute batch-4 benchmarking on a fanless MacBook Air on battery triggers GPU thermal/power scaling (making `k=2` batch-3 verification and adaptive gating outperform fixed `k=3/k=4` on laptop hardware).

Full experiment artifacts live in [`results/`](results/) and [`COMPARISON.md`](COMPARISON.md).

---

## Quick Start (Run Live on Apple Silicon)

```bash
# 1. Create Python 3.12 environment and install MLX + FastAPI
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx mlx-lm fastapi uvicorn pytest httpx

# 2. Download pre-trained V2 weights from GitHub Releases (~140 MB total, 10 seconds!)
mkdir -p weights
gh release download v1.0.0 -R ro-rbl/token-boost -D weights

#    (Or train your own from scratch on Google Colab T4 in ~45 min:)
#    python3 scripts/run_colab_v2.py --session token-boost-v2 --epochs 12 --code-prompts 600 --general-prompts 600

# 3. Launch the live Split-Screen Web Race & Benchmark Dashboard at http://127.0.0.1:8000
./run_demo.sh

# 4. Or run the live color-coded Terminal Visual Race right in your CLI!
.venv/bin/python scripts/visual_bench.py
```

### Run Tests & Live Verification
```bash
# Unit + MLX tree topology + FastAPI route tests (14 tests)
.venv/bin/pytest tests -v

# Live end-to-end verification (starts server, runs live M4 Metal SSE race, checks Headless Chrome DOM + 375/768/1280 screenshots)
.venv/bin/python scripts/verify_web_ui.py
```

---

## Repository Layout

- `token_boost/mlx_engine.py` — Native Apple Silicon MLX inference engine (Baseline, Medusa, Hydra-Sequential, Hydra-Parallel, Margin-Gated Adaptive, and custom 10-node 4D causal tree attention + per-node RoPE).
- `token_boost/web_app.py` & `token_boost/static/index.html` — FastAPI SSE server and zero-dependency split-screen race UI + Simultaneous 1x Replay + Benchmark Dashboard.
- `colab/train_v2_hydra_parallel.py` & `colab/train_qwen3b_heads.py` — Self-distillation data generators and PyTorch head trainers exporting chunked SHA-256-verified fp16 `.safetensors`.
- `colab/bench_3b_t4.py` & `token_boost/m4_mlx_bench.py` & `token_boost/spec_bench.py` — Reproducible cross-hardware benchmark suites (Colab T4, Apple M4 MLX, and `llama.cpp` Metal).
- `tests/` & `scripts/verify_web_ui.py` — Automated unit tests and real Headless Chrome verification gate.

## License
MIT License — see [LICENSE](LICENSE).
