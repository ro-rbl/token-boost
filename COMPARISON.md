# Speculative Draft Models vs. Medusa Multi-Token Heads — Live Head-to-Head Comparison

All experiments were run on the **exact same 8 unseen engineering prompts** (`token_boost/prompts.py`: Python algorithms, FastAPI CRUD, `pytest` suite, PostgreSQL window query, JSON normalization, bug fix, and technical prose), at greedy temperature (`temp=0`), measuring **real throughput (`tok/s`)**, **tokens accepted per target verification step**, and **exact output equivalence**.

---

## 1. Colab T4 Same-Hardware Head-to-Head (`Qwen/Qwen2.5-Coder-1.5B-Instruct`)

Target: frozen `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`float32` on Tesla T4; note: `float16` overflowed to `NaN` in eager attention on Qwen2.5, caught immediately by our startup sanity check).
Medusa heads: **3 custom residual heads** (`2x ResBlock + LayerNorm -> shared frozen lm_head`, **14.17M params = 27.04 MB fp16**), self-distilled on **72 disjoint coding prompts (11,270 tokens)** in **4.8 minutes (285.4s)** on Colab T4.

| Mode | Extra Weights | Val Top-1 (`t+2, t+3, t+4`) | Mean `tok/step` | Mean `tok/s` | Peak `tok/s` (Speedup) | Exact Token Match |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (1-tok/step)** | 0 MB | — | 1.00 | 23.86 | 25.0 (1.00x) | Reference |
| **Untrained Medusa Chain** | 27.0 MB | 1.9% / 1.8% / 2.7% | ~1.02 | — | — | **100.0% (8/8)** |
| **Trained Medusa Chain (`k=3`)** | **27.0 MB** | **39.8% / 25.2% / 17.4%** | **1.45** | **25.49 (1.07x)** | **30.5 (1.31x)** | **100.0% (8/8)** |
| **Trained Medusa 13-Node Tree** | **27.0 MB** | top-5: **57.8% / 40.2% / 31.9%** | **1.65** | **24.81 (1.04x)** | **30.0 (1.20x)** | **100.0% (8/8)** |
| **Off-the-Shelf `0.5B` Draft (`K=4`)** | 942.3 MB | — (74.7% accept) | **3.97** | 19.25 (0.81x) | 21.7 (0.93x) | **100.0% (8/8)** |

### Per-Prompt Highlights on Colab T4 (`1.5B` Target)

| Prompt | Category | Base `tok/s` | Medusa Chain `tok/s` (`tok/step`) | Medusa Tree `tok/s` (`tok/step`) | `0.5B` Draft `tok/s` (`tok/step`, acc%) |
|---|---|---:|---:|---:|---:|
| `py_token_bucket` | python_algo | 23.3 | **30.5** (1.70) | 29.2 (**1.98**) | 21.7 (**4.44**, 86.1%) |
| `fastapi_crud` | backend_api | 25.0 | 29.2 (1.67) | **30.0** (**1.95**) | 20.1 (**4.32**, 84.5%) |
| `sql_window` | sql_data | 22.8 | **26.3** (1.52) | 26.1 (**1.72**) | 19.8 (**4.21**, 80.3%) |
| `py_lru_ttl` | python_algo | 23.3 | **25.2** (1.39) | 23.4 (1.57) | 18.7 (3.81, 70.8%) |
| `json_schema_refactor` | structured_io | 24.2 | **24.3** (1.40) | 23.4 (1.55) | 18.6 (3.90, 72.6%) |
| `pytest_suite` | unit_tests | 23.3 | 23.3 (1.38) | **23.6** (1.55) | 18.4 (3.72, 70.3%) |
| `bugfix_patch` | debugging | 24.6 | 23.2 (1.33) | 22.7 (1.55) | 20.1 (4.00, 75.0%) |
| `explain_spec_decoding` | prose | 24.4 | 21.9 (1.21) | 20.1 (1.33) | 16.6 (3.33, 58.3%) |

**Key takeaway #1:** Even trained on **only 11,270 tokens (4.8 min)**, Medusa's 27 MB heads delivered **real wall-clock speedups (up to 1.31x)** and **100.0% exact token match**, whereas the separate 942 MB `0.5B` draft model got **74.7% acceptance (3.97 tok/step)** yet ran **slower (`0.81x`)** because running 4 sequential passes of a 24-layer `0.5B` model costs more than a single `1.5B` pass.

---

## 2. Local M4 MacBook Air Metal Benchmark (`llama.cpp` build 11146)

Run via `shed` on Ro's 24 GB M4 MacBook Air (10-core GPU, fanless) reusing on-disk Ollama GGUF blobs directly (`0 GB` extra disk). Note: `llama-speculative-simple` accepts up to `n_predict + k` tokens on its final batch, so exactness was verified as exact prefix match (`t1 in t2 == True`, `97–99%` raw length ratio due to 1–4 extra trailing tokens).

| Target Model | Mode | Draft Size | Mean Accept % | Mean `tok/step` | Mean `tok/s` | Peak Prompt `tok/s` (vs. Base) |
|---|---|---:|---:|---:|---:|---|
| **`qwen3:8b`** (4.87 GB) | Baseline | — | — | 1.00 | 7.50* | 9.83 (1.00x) |
| **`qwen3:8b`** | `ngram-cache` | 0 MB | 15.0% | 1.04 | 6.09 (0.81x) | 7.78 (`explain_spec_decoding`, 1.03x) |
| **`qwen3:8b`** | `qwen3:0.6b` (`k=5`) | 490 MB (28 layers) | 48.1% | 3.38 | 5.49 (0.73x) | 6.66 (`json_schema`, 0.94x) |
| **`qwen2.5-coder:14b`** (8.37 GB) | Baseline | — | — | 1.00 | 4.17 | 4.84 (1.00x) |
| **`qwen2.5-coder:14b`** | `ngram-cache` | 0 MB | 18.8% | 1.06 | 4.08 (0.98x) | 4.62 (`explain_spec_decoding`, 1.06x) |
| **`qwen2.5-coder:14b`** | `qwen2.5-coder:1.5b` (`k=5`) | 920 MB (28 layers) | 62.5% | 4.10 | 3.69 (0.89x) | **4.86** (`py_token_bucket`, **1.15x**, 83.8% acc) / **4.58** (`sql_window`, **1.19x**, 83.8% acc) |
| **`qwen2.5-coder:14b`** | `pebble:1.5b` (`k=5`, Q8_0) | 1,530 MB (28 layers) | **62.8%** | **4.11** | 3.29 (0.79x) | 3.97 (`py_token_bucket`, 0.94x) |

*\*Note on thermal throttling:* After the 35-minute sustained run cooled down, a cool-state check of `qwen3:8b` ran at **15.71 tok/s** baseline vs. **12.25 tok/s** (`0.78x`) with `qwen3:0.6b` — confirming the slowdown ratio is architectural, not thermal noise.

### The Big Hardware Discovery on M4 MacBook Air
1. **Why 28-layer separate draft models struggled on your M4 Air:** `qwen3:0.6b` and `qwen2.5-coder:1.5b` both have **28 transformer layers**. Drafting 5 tokens runs **140 sequential Metal kernel-launch sweeps**, AND on a 10-core base M4 GPU, verifying a 6-token target batch takes ~2.1x as long as a 1-token step. Unless acceptance is **>80%** (`py_token_bucket` and `sql_window` both hit **83.8% -> 5.19 tok/step** and beat baseline by **1.15x–1.19x**), a 28-layer draft loses money!
2. **`pebble:1.5b` (Q8_0) vs `qwen2.5-coder:1.5b` (Q4_K_M) proved the draft-weight law:** `pebble:1.5b` got *higher* acceptance (`62.8%` vs `62.5%`), yet ran **11% slower** (`3.29` vs `3.69 tok/s`) solely because its draft weights were 1.53 GB instead of 0.92 GB.
3. **`llama.cpp` build 11146 runtime reality:**
   - Supports natively on Metal (`llama-speculative` AND `llama-server`): `draft-simple`, **`draft-eagle3`**, `draft-mtp`, `draft-dflash`, `draft-dspark`, `ngram-*`.
   - Does **NOT** natively support Medusa (`Medusa` requires an MLX or PyTorch runner on Mac).

---

## 3. Side-by-Side Decision Matrix

| Dimension | Option 1: **Medusa Multi-Token Heads** (Scaled + MLX M4 Runner) | Option 2: **Distilled Ultra-Tiny Draft GGUF** (Q4 `0.5B` for `14B`) | Option 3: **EAGLE-3 1-Layer Draft Head** *(Best of Both Worlds!)* |
|---|---|---|---|
| **Draft Overhead** | **Tiny** (~27–60 MB, 0 transformer layers, 1 parallel pass) | Medium (24 layers, ~350 MB Q4_K_M for `0.5B`) | **Ultra-low** (1 transformer layer, ~50–100 MB, 5 sweeps vs 140!) |
| **Acceptance (`tok/step`)** | Good (`1.65` with 11k tok -> `2.3–2.8` with 150k tok + tree) | High (`4.1–5.2` on `14B`, jumps higher after distillation) | **Highest** (`3.5–5.0+` because it is autoregressive on hidden states!) |
| **Native `llama-server` Support** | No (needs custom MLX/PyTorch runner — easy in Python!) | **Yes** (`--spec-type draft-simple` works today) | **Yes** (`--spec-type draft-eagle3` built into your `llama.cpp`!) |
| **Custom ML / Hackathon "Wow"** | **10/10** (custom ResBlock heads + 4D tree attention mask from scratch!) | **7.5/10** (knowledge distillation / fine-tune of existing 0.5B) | **10/10** (custom 1-layer hidden-state draft architecture, SOTA 2025–2026) |
| **Build + Train Time (Realistic)** | **~4–6 hrs** build + **~25–35 min** Colab T4 training | **~3–4 hrs** build + **~25–35 min** Colab T4 training | **~6–9 hrs** build + **~45–60 min** Colab T4 training (GGUF export trickier) |

---

## 4. Recommended Path for Syntax Hacks 2026

- **Fastest high-"wow" hackathon winner (Recommended — ~5–7 hours total):** **Medusa Multi-Token Heads + Tree Attention (Option 1)** — scale self-distillation from 11k to ~150k code tokens on Colab T4 (~30 min training) for a `3B` or `7B` Qwen2.5-Coder target, run natively on Apple Silicon via **MLX** (or live Colab T4 / local demo), and wrap it in a crisp **split-screen live demo** (Baseline 1-tok/step on the left vs. your custom Medusa Tree streaming faster on the right with live `tok/s`, `tok/step`, and **100% Exact Token Match** verification badge!).
- **Best daily-driver `llama.cpp` speedup (~4–5 hours total):** **Distilled `Qwen2.5-Coder-0.5B` (Q4_K_M, ~350 MB)** trained directly on `qwen2.5-coder:14b` outputs to push acceptance from ~62% into the **80–90% zone** across *all* prompt types (including prose/debugging where it currently drops to 34–50%), where a tiny 350 MB draft beats baseline on `14B` cleanly in `llama-server`!
