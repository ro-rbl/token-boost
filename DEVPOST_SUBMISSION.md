# TokenBoost — Syntax Hacks 2026 Devpost Submission Pack

## Project Title
**TokenBoost: Custom-Trained Multi-Token Heads (Hydra-Parallel & Medusa) + 4D Tree Attention for Exact-Match Local LLM Acceleration**

## Tagline (Short Description)
Custom zero-attention multi-token heads trained from scratch via self-distillation to accelerate local LLMs on Apple Silicon & Tesla T4 with cryptographic 100% exact token-stream verification.

---

## Inspiration
Running smart local LLMs on a laptop feels painfully slow—even on an Apple Silicon MacBook Air—because standard autoregressive decoding generates only **one token per full pass** through all 36+ transformer layers. When we benchmarked standard speculative decoding (`llama.cpp` with `qwen3:0.6b` and `qwen2.5-coder:1.5b` draft models) on a 24 GB M4 MacBook Air, we hit a surprising real-world wall: off-the-shelf tiny draft models still have **28 transformer layers**, causing 140 sequential GPU sweeps per step and actually running **slower (`0.73x–0.89x`)** than baseline!

We wanted to go below the API-wrapper level and build a real LLM internals solution from scratch: custom multi-token prediction heads with **zero transformer attention layers**, trained on our own self-distilled data, running natively on Apple Silicon Metal with mathematical proof that output quality never degrades by a single token.

## What It Does
TokenBoost bolts lightweight, custom-trained multi-token prediction heads (**64–76 MB**, zero attention layers) directly onto a frozen `Qwen2.5-3B-Instruct` model and verifies multiple candidate tokens in a **single** GPU forward pass:
- **Live Split-Screen Race UI (`http://127.0.0.1:8000`):** Type any prompt (or click 6 built-in presets across Python, FastAPI, SQL, Tech, Study Plans, and Fiction), stream **Baseline (1 tok/step)** vs. **TokenBoost (multi-token)** live on M4 Metal, color-code every accepted draft token burst (`Base t+1`, `Draft +1`, `+2`, `+3`, `+4`), click **Simultaneous 1x Replay** to watch the recorded race side-by-side, and verify **identical SHA-256 token hashes**.
- **Cross-Hardware Benchmarks Dashboard:** Interactive charts comparing **NVIDIA Tesla T4**, **Apple M4 MLX**, **Colab T4 V2 Training Ablations**, and our **`llama.cpp` 28-layer draft hardware discovery**.

## How We Built It
1. **Self-Distillation Pipeline on Google Colab T4:** Generated **172,166 train + 8,957 validation tokens** across 1,260 diverse Python coding and general instruction prompts directly from frozen `Qwen/Qwen2.5-3B-Instruct` (guaranteeing zero distribution shift), cached post-RMSNorm hidden states, and trained two architectures from scratch:
   - **Medusa V2 (64.1 MB fp16):** 4 parallel 2-layer residual MLP heads predicting `t+2..t+5` from `h_t`, sharing the frozen `lm_head`.
   - **Hydra-Parallel V2 (76.1 MB fp16):** Our hardware-aware architecture discovered after sub-millisecond M4 profiling revealed serial Hydra paid **6.52 ms** for 3 sequential `lm_head` sweeps vs. **2.80 ms** for batched parallel heads. Hydra-Parallel fuses `h_t` with the **already-known exact token embedding `embed(t+1)`** via a shared bottleneck trunk and predicts all 4 future tokens in **one** batched `lm_head` projection—jumping validation top-1 accuracy from `48.6%` to **`53.1%`** (`2.129` expected tokens/step).
2. **Native Apple Silicon MLX Engine (`token_boost/mlx_engine.py`):**
   - Loads PyTorch-exported `.safetensors` directly into Apple Silicon Metal alongside `mlx-community/Qwen2.5-3B-Instruct-4bit`.
   - Implements **exact chain verification**, **10-node 4D causal tree attention** with custom per-node NeoX RoPE (`max diff 0.00195` vs. native `mlx-lm`) and KV-cache compaction, plus **0.1 ms `fp16` top-2 logit-margin adaptive gating** to avoid wasted drafts on high-entropy prose.
3. **Full Verification Suite:** 14 automated `pytest` tests + live Headless Chrome `webverify` checking DOM hydration, live M4 Metal SSE racing, and mobile/tablet/desktop breakpoints (`375px / 768px / 1280px`).

## Challenges We Ran Into (and Solved with Profiling!)
- **Silent `fp16` NaN Overflow on Qwen2.5:** Our startup sanity assertion (`|lm_head(h) - logits|_max < 1e-2`) caught an `fp16` eager-attention NaN overflow on Colab T4 in 60 seconds; switching to `sdpa` achieved `0.000000` error and **3.0x faster** data generation (`236 tok/s` vs. `24 tok/s` in `bf16`).
- **Hidden `16.7 ms` `logsumexp` Regression:** Adding naive `float32 logsumexp` confidence gating over 151,936 vocab logits added `16.7 ms` per step! Profiling caught it immediately; replacing it with `fp16` top-2 logit margins dropped overhead to **0.1 ms** and recovered **+22 tok/s**.
- **Fanless Laptop Thermal & Batch-Cliff Physics:** Micro-profiling exposed an M4 10-core GPU batch cliff (`23.3 ms` at batch-3 vs. `26.7 ms` at batch-4) and battery thermal throttling during long batch-4 loops, guiding us to `k=2` (batch-3) + adaptive gating on laptop hardware.

## Accomplishments We're Proud Of
- **100.0% Exact Token-for-Token Match (60/60 runs = 12/12 prompts on Tesla T4; live identical SHA-256 on M4 Metal).**
- **Up to `1.525x` live speedup on Apple M4 Metal (`43.7 -> 66.64 tok/s`, `2.087 tok/step`)** and **`1.28x` average coding speedup (`1.42x` peak)** on NVIDIA Tesla T4 with zero external draft model.
- Built a complete, end-to-end, reproducible ML systems project—from raw PyTorch training loops and custom 4D tree attention masks down to a live split-screen web demo.

---

## 3-Minute Demo Video Script (For Recording)
- **0:00–0:30 (The Hook):** Show a slow 1-token-at-a-time local LLM response and explain *why*—memory bandwidth bound, reading billions of weights just to write 1 word. Mention our discovery that off-the-shelf 28-layer draft models actually slow down an M4 MacBook Air.
- **0:30–1:30 (Live Split-Screen Race!):** Open `http://127.0.0.1:8000` (`./run_demo.sh`), pick `[Code] Python Rate Limiter` or type `Write a concise Python function is_palindrome(s).`, click **Race on M4 Metal**, then click **Simultaneous 1x Replay**. Point out the glowing multi-token bursts (`+1/+2/+3` tokens landing in ONE GPU pass!) and zoom in on the green **`100.0% Exact Token-for-Token Match Verified` + identical SHA-256 hashes** banner!
- **1:30–2:20 (Benchmarks & Custom Architecture):** Switch to Tab 2 (**M4 & Colab Benchmarks**) and Tab 3 (**How It Works**). Highlight Hydra-Parallel's **53.1% top-1** validation accuracy (`2.13 tok/step`), **1.42x peak / 12/12 exact match** on Tesla T4, and our sub-millisecond M4 profiling discovery that inspired `Hydra-Parallel` (`1x lm_head` instead of `3x`).
- **2:20–3:00 (Wrap-up):** Show the clean open-source repo, 14 passing tests, and how anyone with a Mac or free Colab T4 can train their own custom multi-token speed booster heads in under an hour.
