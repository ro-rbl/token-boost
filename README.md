![TokenBoost Desktop UI](docs/screenshots/desktop_1280.png)

# TokenBoost

**Accelerate local LLMs with zero-attention multi-token heads and 100% bit-exact greedy outputs.**

TokenBoost trains tiny MLP draft heads directly on `Qwen2.5-3B-Instruct`'s hidden states—no separate draft model, no extra transformer attention layers, and SHA-256 verification built into a live Apple Silicon MLX split-screen race UI.

## Why TokenBoost?

- **Fixes draft-model slowdown on Apple Silicon** — A 28-layer `0.6B` draft model triggers 140 sequential Metal sweeps per 5 tokens and ran *slower* (`0.73×–0.78×`). TokenBoost's zero-attention heads run in one batched `lm_head` matmul.
- **Hydra-Parallel V2 (76.1 MB)** — Conditions on the already-known token `embed(t+1)` to predict `t+2..t+5` in a single `lm_head` pass (`2.80 ms` vs `6.52 ms` for serial heads on M4).
- **100% mathematically identical outputs** — Every benchmark prompt (60/60 on T4, plus live M4 runs) matches baseline greedy decoding bit-for-bit via SHA-256.
- **Adaptive gating & 4D tree attention** — Uses a `0.1 ms` top-2 logit-margin gate to adapt draft length `k ∈ {0..4}`, plus a pure-MLX 10-node 4D causal tree verifier.

![How TokenBoost Multi-Token Burst Verification Works](docs/charts/how_it_works_burst.svg)

## Quick Start (Apple Silicon)

Requires Python 3.12, `uv`, and `gh` CLI (to grab pre-trained weights from Releases).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx mlx-lm fastapi uvicorn pytest httpx

# Download pre-trained V2 weights (~140 MB, ~10s)
mkdir -p weights
gh release download v1.0.0 -R ro-rbl/token-boost -D weights

# Launch the split-screen web race at http://127.0.0.1:8000
./run_demo.sh
```

Or run the live terminal race:

```bash
.venv/bin/python scripts/visual_bench.py
```

## Benchmark Results (`Qwen2.5-3B-Instruct`, Greedy)

Evaluated on 12 held-out prompts (6 coding/SQL/FastAPI + 6 general/math/writing).

### NVIDIA Tesla T4 (`fp16` + SDPA)

| Mode | Overall `tok/s` | Coding `tok/s` | Peak Speedup | Mean `tok/step` | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | 22.60 (1.00×) | 22.48 (1.00×) | 1.00× | 1.00 | 12/12 |
| Medusa V2 (`k=3`) | 24.61 (1.09×) | 26.44 (1.18×) | 1.36× | 1.39 | **12/12** |
| **Hydra-Parallel V2 (`k=3`)** | **26.27 (1.16×)** | **28.25 (1.26×)** | **1.42×** | **1.49** | **12/12** |
| **Hydra-Parallel V2 (`k=4`)** | **26.45 (1.17×)** | **28.80 (1.28×)** | **1.41×** | **1.50** | **12/12** |

![NVIDIA Tesla T4 12-Prompt Speedup Chart](docs/charts/t4_speedup_chart.svg)

### Apple M4 MacBook Air (MLX `4bit`)

- **Live split-screen demo** (`is_palindrome`, `hydra-parallel-chain k=2`): **43.7 → 66.64 tok/s (`1.525×`)**, `2.087 tok/step`, identical SHA-256.
- **Coding prompts (cool M4):** `py_token_bucket` hit **59.9 tok/s (`1.26×`)** and `fastapi_crud` hit **62.1 tok/s (`1.30×`)** with adaptive gating (100% exact).

![Apple Silicon M4 Hardware Discovery](docs/charts/m4_hardware_discovery.svg)

<details>
<summary><strong>Training metrics, M4 micro-profile, tests & repo layout</strong></summary>

**Colab T4 self-distillation (172,166 train / 8,957 val tokens):**

| Architecture | Size | Val Top-1 (`t+2..t+5`) | Expected `tok/step` |
| :--- | :---: | :--- | :---: |
| Untrained floor | 64.1 MB | 1.9% / 1.8% / 2.7% / — | 1.02 |
| Medusa V2 | 64.1 MB | 48.6% / 33.3% / 25.6% / 19.5% | 2.015 |
| **Hydra-Parallel V2** | **76.1 MB** | **53.1% / 36.2% / 27.7% / 20.8%** | **2.129** |

**M4 target forward-pass timings:** `1-tok: 20.99 ms` | `2-tok: 22.39 ms` | `3-tok: 23.32 ms` | `4-tok: 26.71 ms`. Because sustained batch-4 loads thermally throttle a fanless MacBook Air on battery, `k=2` + adaptive gating beats fixed `k=3/k=4` on laptop hardware.

**Train from scratch on Colab T4 (~45 min):**
```bash
python3 scripts/run_colab_v2.py --session token-boost-v2 --epochs 12 --code-prompts 600 --general-prompts 600
```

**Run tests & headless UI verification:**
```bash
.venv/bin/pytest tests -v
.venv/bin/python scripts/verify_web_ui.py
```

**Layout:** `token_boost/mlx_engine.py` (MLX inference + 4D tree attention), `token_boost/web_app.py` (FastAPI SSE demo), `colab/` (trainers & T4 benchmarks), `results/` & [`COMPARISON.md`](COMPARISON.md).

</details>

## License

[MIT](LICENSE)
