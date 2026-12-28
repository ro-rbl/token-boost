"""Native Apple Silicon MLX inference engine for TokenBoost.

Runs Qwen2.5-3B-Instruct-4bit on M4 Metal with custom-trained:
  - Standard Medusa Multi-Token Heads (parallel residual blocks -> shared lm_head)
  - Hydra Token-Conditioned Multi-Token Heads (sequential 0-attention MLP heads -> shared lm_head)
  - Exact Chain Verification AND Exact 10-Node Tree Verification (custom 4D causal tree mask + per-node RoPE)

Every speculative mode guarantees exact greedy token-for-token equivalence to standard
1-token autoregressive decoding and emits live per-step burst telemetry for the web UI.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Generator

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise assistant."


def format_chatml(user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
# MLX Mirror Modules (exact weight parity with Colab PyTorch safetensors)
# ---------------------------------------------------------------------------


def _linear_op(x: mx.array, weight: Any, bias: mx.array) -> mx.array:
    """Supports both fp16 Linear weights and 4-bit MLX quantized (w, scales, biases) tuples/lists."""
    if isinstance(weight, (tuple, list)):
        qw, qs, qb = weight
        return mx.quantized_matmul(x, qw, qs, qb, transpose=True, group_size=64, bits=4) + bias
    return x @ weight.T + bias


def _maybe_quantize_weights(weights: dict[str, mx.array], quantize_4bit: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in weights.items():
        v16 = v.astype(mx.float16)
        if quantize_4bit and k.endswith(".weight") and v16.ndim == 2 and v16.shape[-1] % 64 == 0:
            out[k] = mx.quantize(v16, group_size=64, bits=4)
        else:
            out[k] = v16
    return out


class MLXMedusaHeads:
    """Loads fp16 Medusa safetensors exported from Colab PyTorch into pure MLX ops (optional 4-bit)."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        num_heads: int = 4,
        num_layers: int = 2,
        quantize_4bit: bool = True,
    ) -> None:
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.quantize_4bit = quantize_4bit
        self.weights = _maybe_quantize_weights(weights, quantize_4bit)

    @classmethod
    def from_safetensors(
        cls, path: Path, num_heads: int = 4, num_layers: int = 2, quantize_4bit: bool = True
    ) -> "MLXMedusaHeads":
        raw = mx.load(str(path))
        return cls(raw, num_heads=num_heads, num_layers=num_layers, quantize_4bit=quantize_4bit)

    @classmethod
    def zero_init(
        cls, hidden_size: int = 2048, num_heads: int = 4, num_layers: int = 2, quantize_4bit: bool = False
    ) -> "MLXMedusaHeads":
        w: dict[str, mx.array] = {}
        for k in range(num_heads):
            for l in range(num_layers):
                w[f"blocks.{k}.{l}.linear.weight"] = mx.zeros((hidden_size, hidden_size), dtype=mx.float16)
                w[f"blocks.{k}.{l}.linear.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
            w[f"norms.{k}.weight"] = mx.ones((hidden_size,), dtype=mx.float16)
            w[f"norms.{k}.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
        return cls(w, num_heads=num_heads, num_layers=num_layers, quantize_4bit=quantize_4bit)

    def _layer_norm(self, x: mx.array, w: mx.array, b: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, w, b, eps=1e-5)

    def predict_hidden(self, h: mx.array, active_heads: int | None = None) -> list[mx.array]:
        k_use = self.num_heads if active_heads is None else min(active_heads, self.num_heads)
        h16 = h.astype(mx.float16)
        outs: list[mx.array] = []
        for k in range(k_use):
            x = h16
            for l in range(self.num_layers):
                lw = self.weights[f"blocks.{k}.{l}.linear.weight"]
                lb = self.weights[f"blocks.{k}.{l}.linear.bias"]
                x = x + nn.silu(_linear_op(x, lw, lb))
            nw = self.weights[f"norms.{k}.weight"]
            nb = self.weights[f"norms.{k}.bias"]
            outs.append(self._layer_norm(x, nw, nb))
        return outs


class MLXHydraParallelHeads:
    """Hardware-aware t+1-Conditioned Parallel Multi-Token Heads (1x lm_head matmul, optional 4-bit)."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        num_heads: int = 4,
        num_layers: int = 2,
        quantize_4bit: bool = True,
    ) -> None:
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.quantize_4bit = quantize_4bit
        self.weights = _maybe_quantize_weights(weights, quantize_4bit)

    @classmethod
    def from_safetensors(
        cls, path: Path, num_heads: int = 4, num_layers: int = 2, quantize_4bit: bool = True
    ) -> "MLXHydraParallelHeads":
        raw = mx.load(str(path))
        return cls(raw, num_heads=num_heads, num_layers=num_layers, quantize_4bit=quantize_4bit)

    @classmethod
    def zero_init(
        cls, hidden_size: int = 2048, num_heads: int = 4, bottleneck: int = 1024, num_layers: int = 2
    ) -> "MLXHydraParallelHeads":
        w: dict[str, mx.array] = {
            "embed_norm.weight": mx.ones((hidden_size,), dtype=mx.float16),
            "embed_norm.bias": mx.zeros((hidden_size,), dtype=mx.float16),
            "fuse_fc1.weight": mx.zeros((bottleneck, hidden_size * 2), dtype=mx.float16),
            "fuse_fc1.bias": mx.zeros((bottleneck,), dtype=mx.float16),
            "fuse_fc2.weight": mx.zeros((hidden_size, bottleneck), dtype=mx.float16),
            "fuse_fc2.bias": mx.zeros((hidden_size,), dtype=mx.float16),
            "fuse_norm.weight": mx.ones((hidden_size,), dtype=mx.float16),
            "fuse_norm.bias": mx.zeros((hidden_size,), dtype=mx.float16),
        }
        for k in range(num_heads):
            for l in range(num_layers):
                w[f"blocks.{k}.{l}.linear.weight"] = mx.zeros((hidden_size, hidden_size), dtype=mx.float16)
                w[f"blocks.{k}.{l}.linear.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
            w[f"norms.{k}.weight"] = mx.ones((hidden_size,), dtype=mx.float16)
            w[f"norms.{k}.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
        return cls(w, num_heads=num_heads, num_layers=num_layers, quantize_4bit=False)

    def predict_hidden(
        self, h: mx.array, t1_embed: mx.array, active_heads: int | None = None
    ) -> list[mx.array]:
        k_use = self.num_heads if active_heads is None else min(active_heads, self.num_heads)
        h16 = h.astype(mx.float16)
        e = mx.fast.layer_norm(
            t1_embed.astype(mx.float16),
            self.weights["embed_norm.weight"],
            self.weights["embed_norm.bias"],
            eps=1e-5,
        )
        cat = mx.concatenate([h16, e], axis=-1)
        u = nn.silu(_linear_op(cat, self.weights["fuse_fc1.weight"], self.weights["fuse_fc1.bias"]))
        z = mx.fast.layer_norm(
            h16 + _linear_op(u, self.weights["fuse_fc2.weight"], self.weights["fuse_fc2.bias"]),
            self.weights["fuse_norm.weight"],
            self.weights["fuse_norm.bias"],
            eps=1e-5,
        )
        outs: list[mx.array] = []
        for k in range(k_use):
            x = z
            for l in range(self.num_layers):
                lw = self.weights[f"blocks.{k}.{l}.linear.weight"]
                lb = self.weights[f"blocks.{k}.{l}.linear.bias"]
                x = x + nn.silu(_linear_op(x, lw, lb))
            outs.append(mx.fast.layer_norm(x, self.weights[f"norms.{k}.weight"], self.weights[f"norms.{k}.bias"], eps=1e-5))
        return outs


class MLXHydraHeads:
    """Loads fp16 Hydra token-conditioned safetensors exported from Colab PyTorch into pure MLX ops."""

    def __init__(self, weights: dict[str, mx.array], num_heads: int = 4) -> None:
        self.num_heads = num_heads
        self.weights = {k: v.astype(mx.float16) for k, v in weights.items()}

    @classmethod
    def from_safetensors(cls, path: Path, num_heads: int = 4) -> "MLXHydraHeads":
        raw = mx.load(str(path))
        return cls(raw, num_heads=num_heads)

    @classmethod
    def zero_init(
        cls, hidden_size: int = 2048, num_heads: int = 4, bottleneck: int = 1024
    ) -> "MLXHydraHeads":
        w: dict[str, mx.array] = {}
        for k in range(num_heads):
            w[f"steps.{k}.embed_norm.weight"] = mx.ones((hidden_size,), dtype=mx.float16)
            w[f"steps.{k}.embed_norm.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
            w[f"steps.{k}.fc1.weight"] = mx.zeros((bottleneck, hidden_size * 2), dtype=mx.float16)
            w[f"steps.{k}.fc1.bias"] = mx.zeros((bottleneck,), dtype=mx.float16)
            w[f"steps.{k}.fc2.weight"] = mx.zeros((hidden_size, bottleneck), dtype=mx.float16)
            w[f"steps.{k}.fc2.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
            w[f"steps.{k}.res.weight"] = mx.zeros((hidden_size, hidden_size), dtype=mx.float16)
            w[f"steps.{k}.res.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
            w[f"steps.{k}.out_norm.weight"] = mx.ones((hidden_size,), dtype=mx.float16)
            w[f"steps.{k}.out_norm.bias"] = mx.zeros((hidden_size,), dtype=mx.float16)
        return cls(w, num_heads=num_heads)

    def step(self, k: int, state: mx.array, tok_embed: mx.array) -> tuple[mx.array, mx.array]:
        """Run single Hydra step k: (state [..., H], tok_embed [..., H]) -> (next_state, out_h)."""
        s = state.astype(mx.float16)
        e = mx.fast.layer_norm(
            tok_embed.astype(mx.float16),
            self.weights[f"steps.{k}.embed_norm.weight"],
            self.weights[f"steps.{k}.embed_norm.bias"],
            eps=1e-5,
        )
        cat = mx.concatenate([s, e], axis=-1)
        u = nn.silu(cat @ self.weights[f"steps.{k}.fc1.weight"].T + self.weights[f"steps.{k}.fc1.bias"])
        s = s + (u @ self.weights[f"steps.{k}.fc2.weight"].T + self.weights[f"steps.{k}.fc2.bias"])
        s = s + nn.silu(s @ self.weights[f"steps.{k}.res.weight"].T + self.weights[f"steps.{k}.res.bias"])
        h_out = mx.fast.layer_norm(
            s,
            self.weights[f"steps.{k}.out_norm.weight"],
            self.weights[f"steps.{k}.out_norm.bias"],
            eps=1e-5,
        )
        return s, h_out


# ---------------------------------------------------------------------------
# Compact 10-Node Tree Topology + Custom Per-Node RoPE & 4D Tree Attention
# ---------------------------------------------------------------------------


def build_compact_tree_spec() -> tuple[list[tuple[int, ...]], list[int], list[int], list[list[int]]]:
    """10-node branching tree tailored for M4 Metal batch latency sweet spot (~1.5x 1-tok)."""
    paths: list[tuple[int, ...]] = [
        (),            # 0: root (t+1)
        (0,),          # 1: h0 top-1
        (1,),          # 2: h0 top-2
        (0, 0),        # 3: h0[0] -> h1[0]
        (0, 1),        # 4: h0[0] -> h1[1]
        (1, 0),        # 5: h0[1] -> h1[0]
        (0, 0, 0),     # 6: h0[0] -> h1[0] -> h2[0]
        (0, 0, 1),     # 7: h0[0] -> h1[0] -> h2[1]
        (0, 1, 0),     # 8: h0[0] -> h1[1] -> h2[0]
        (0, 0, 0, 0),  # 9: h0[0] -> h1[0] -> h2[0] -> h3[0]
    ]
    path_to_idx = {p: i for i, p in enumerate(paths)}
    parents = [-1 if len(p) == 0 else path_to_idx[p[:-1]] for p in paths]
    depths = [len(p) for p in paths]
    children: list[list[int]] = [[] for _ in paths]
    for idx, par in enumerate(parents):
        if par >= 0:
            children[par].append(idx)
    return paths, parents, depths, children


def build_tree_ancestor_mask(parents: list[int]) -> mx.array:
    """Boolean [N, N] matrix where M[i, j] is True iff node j is an ancestor of (or equal to) node i."""
    n = len(parents)
    rows = [[False] * n for _ in range(n)]
    for i in range(n):
        curr = i
        while curr >= 0:
            rows[i][curr] = True
            curr = parents[curr]
    return mx.array(rows, dtype=mx.bool_)


def apply_custom_rope(x: mx.array, positions: mx.array, inv_freq: mx.array) -> mx.array:
    """Apply exact NeoX-style (Qwen2 traditional=False) RoPE at arbitrary per-token positions.

    Args:
        x: [B, n_heads, L, head_dim]
        positions: [L] integer positions
        inv_freq: [head_dim // 2] float32 inverse frequencies
    """
    half = x.shape[-1] // 2
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [L, half]
    cos = mx.cos(angles)[None, None, :, :].astype(x.dtype)
    sin = mx.sin(angles)[None, None, :, :].astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def qwen2_tree_forward(
    model: Any,
    tree_ids: mx.array,
    positions: mx.array,
    tree_bool_mask: mx.array,
    cache: list[Any],
    inv_freq: mx.array,
) -> mx.array:
    """Run all 36 Qwen2 layers on a branching candidate tree with custom 4D mask & per-node RoPE."""
    qwen = model.model
    h = qwen.embed_tokens(tree_ids)  # [1, N, D]
    B, L, _ = h.shape
    past_len = cache[0].offset

    # Build [1, 1, N, past_len + N] boolean mask (True = attend, False = mask out)
    prefix_ok = mx.ones((L, past_len), dtype=mx.bool_)
    full_mask = mx.concatenate([prefix_ok, tree_bool_mask], axis=1)[None, None, :, :]

    for layer, c in zip(qwen.layers, cache):
        norm_x = layer.input_layernorm(h)
        attn = layer.self_attn
        q = attn.q_proj(norm_x).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(norm_x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(norm_x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        q = apply_custom_rope(q, positions, inv_freq)
        k = apply_custom_rope(k, positions, inv_freq)
        k, v = c.update_and_fetch(k, v)

        attn_out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=attn.scale, mask=full_mask
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        h = h + attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    return qwen.norm(h)


def compact_kv_cache_after_tree(
    cache: list[Any], past_len: int, accepted_nodes: list[int]
) -> None:
    """Copy accepted tree-node KV entries right after `past_len` and roll back `offset`."""
    new_len = past_len + len(accepted_nodes)
    if accepted_nodes == list(range(len(accepted_nodes))):
        # Fast path: accepted nodes are already contiguous from 0..m-1!
        for c in cache:
            c.offset = new_len
        return
    idx_arr = mx.array([past_len + idx for idx in accepted_nodes], dtype=mx.int32)
    for c in cache:
        sel_k = mx.take(c.keys, idx_arr, axis=2)
        sel_v = mx.take(c.values, idx_arr, axis=2)
        c.keys[..., past_len:new_len, :] = sel_k
        c.values[..., past_len:new_len, :] = sel_v
        c.offset = new_len


# ---------------------------------------------------------------------------
# Unified Inference Engine with Streaming Telemetry
# ---------------------------------------------------------------------------


@dataclass
class GenerationResult:
    mode: str
    tokens: list[int]
    text: str
    num_tokens: int
    steps: int
    tokens_per_step: float
    draft_accept_rate: float | None
    elapsed_s: float
    tok_s: float
    sha256_tokens: str

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("tokens", None)
        return d


def hash_token_ids(tokens: list[int]) -> str:
    payload = ",".join(str(t) for t in tokens).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


class TokenBoostEngine:
    """Holds the frozen MLX 4-bit base model plus optional Medusa & Hydra head weights."""

    def __init__(
        self,
        model_id: str = DEFAULT_MLX_MODEL,
        medusa_path: Path | None = None,
        hydra_path: Path | None = None,
        hydra_parallel_path: Path | None = None,
        quantize_heads_4bit: bool = True,
    ) -> None:
        self.model_id = model_id
        self.model, self.tokenizer = mlx_load(model_id)
        self.args = self.model.args
        self.hidden_size = int(self.args.hidden_size)
        self.head_dim = self.hidden_size // int(self.args.num_attention_heads)
        self.rope_theta = float(getattr(self.args, "rope_theta", 1_000_000.0))
        self.inv_freq = 1.0 / (
            self.rope_theta ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        )
        self.eos_ids: set[int] = set()
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        if hasattr(self.tokenizer, "eos_token_ids") and self.tokenizer.eos_token_ids:
            self.eos_ids.update(int(x) for x in self.tokenizer.eos_token_ids)

        self.medusa: MLXMedusaHeads | None = None
        self.hydra: MLXHydraHeads | None = None
        self.hydra_parallel: MLXHydraParallelHeads | None = None
        if medusa_path and medusa_path.is_file():
            self.medusa = MLXMedusaHeads.from_safetensors(medusa_path, quantize_4bit=quantize_heads_4bit)
        if hydra_path and hydra_path.is_file():
            self.hydra = MLXHydraHeads.from_safetensors(hydra_path)
        if hydra_parallel_path and hydra_parallel_path.is_file():
            self.hydra_parallel = MLXHydraParallelHeads.from_safetensors(
                hydra_parallel_path, quantize_4bit=quantize_heads_4bit
            )

        self.tree_paths, self.tree_parents, self.tree_depths, self.tree_children = build_compact_tree_spec()
        self.tree_bool_mask = build_tree_ancestor_mask(self.tree_parents)
        self.tree_depths_mx = mx.array(self.tree_depths, dtype=mx.int32)

    def project_logits(self, h: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(h)
        return self.model.lm_head(h)

    def embed_token(self, tok_id: int) -> mx.array:
        return self.model.model.embed_tokens(mx.array([tok_id], dtype=mx.int32))  # [1, H]

    def embed_tokens_batch(self, tok_ids: list[int]) -> mx.array:
        return self.model.model.embed_tokens(mx.array(tok_ids, dtype=mx.int32))  # [B, H]

    def encode_prompt(self, user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> mx.array:
        formatted = format_chatml(user_prompt, system_prompt=system_prompt)
        return mx.array([self.tokenizer.encode(formatted)], dtype=mx.int32)

    def _decode_piece(self, token_ids: list[int]) -> str:
        # Filter EOS tokens from displayed text
        vis = [t for t in token_ids if t not in self.eos_ids]
        return self.tokenizer.decode(vis) if vis else ""

    def stream_generate(
        self,
        user_prompt: str,
        *,
        mode: str = "hydra-chain",
        max_new_tokens: int = 160,
        num_drafts: int = 3,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> Generator[dict[str, Any], None, GenerationResult]:
        """Stream live decoding events and return final GenerationResult."""
        if mode == "baseline":
            return (yield from self._stream_baseline(user_prompt, max_new_tokens, system_prompt))
        if mode == "medusa-chain":
            return (yield from self._stream_chain(user_prompt, "medusa", max_new_tokens, num_drafts, system_prompt, adaptive=False))
        if mode == "medusa-adaptive":
            return (yield from self._stream_chain(user_prompt, "medusa", max_new_tokens, num_drafts, system_prompt, adaptive=True))
        if mode == "hydra-chain":
            return (yield from self._stream_chain(user_prompt, "hydra", max_new_tokens, num_drafts, system_prompt, adaptive=False))
        if mode == "hydra-parallel-chain":
            return (yield from self._stream_chain(user_prompt, "hydra-parallel", max_new_tokens, num_drafts, system_prompt, adaptive=False))
        if mode == "hydra-parallel-adaptive":
            return (yield from self._stream_chain(user_prompt, "hydra-parallel", max_new_tokens, num_drafts, system_prompt, adaptive=True))
        if mode == "medusa-tree":
            return (yield from self._stream_tree(user_prompt, "medusa", max_new_tokens, system_prompt))
        if mode == "hydra-tree":
            return (yield from self._stream_tree(user_prompt, "hydra", max_new_tokens, system_prompt))
        if mode == "hydra-parallel-tree":
            return (yield from self._stream_tree(user_prompt, "hydra-parallel", max_new_tokens, system_prompt))
        raise ValueError(f"Unknown decoding mode: {mode!r}")

    def generate(
        self,
        user_prompt: str,
        *,
        mode: str = "hydra-chain",
        max_new_tokens: int = 160,
        num_drafts: int = 3,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> GenerationResult:
        gen = self.stream_generate(
            user_prompt,
            mode=mode,
            max_new_tokens=max_new_tokens,
            num_drafts=num_drafts,
            system_prompt=system_prompt,
        )
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value

    def _stream_baseline(
        self, user_prompt: str, max_new_tokens: int, system_prompt: str
    ) -> Generator[dict[str, Any], None, GenerationResult]:
        ids = self.encode_prompt(user_prompt, system_prompt)
        cache = make_prompt_cache(self.model)

        # Prefill (excluded from decode tok/s timing, or measured separately; we time pure decode after prefill)
        h = self.model.model(ids, cache=cache)
        logits = self.project_logits(h[:, -1:, :])
        next_tok = int(mx.argmax(logits[0, 0], axis=-1).item())

        t0 = time.perf_counter()
        generated: list[int] = [next_tok]
        steps = 1
        yield {
            "event": "step",
            "mode": "baseline",
            "step": steps,
            "base_token": next_tok,
            "accepted_drafts": [],
            "rejected_drafts": [],
            "base_text": self._decode_piece([next_tok]),
            "draft_texts": [],
            "total_tokens": len(generated),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "tok_s": 0.0,
            "tokens_per_step": 1.0,
        }

        while len(generated) < max_new_tokens and next_tok not in self.eos_ids:
            step_in = mx.array([[next_tok]], dtype=mx.int32)
            h = self.model.model(step_in, cache=cache)
            logits = self.project_logits(h[:, -1:, :])
            next_tok = int(mx.argmax(logits[0, 0], axis=-1).item())
            generated.append(next_tok)
            steps += 1
            elapsed = time.perf_counter() - t0
            yield {
                "event": "step",
                "mode": "baseline",
                "step": steps,
                "base_token": next_tok,
                "accepted_drafts": [],
                "rejected_drafts": [],
                "base_text": self._decode_piece([next_tok]),
                "draft_texts": [],
                "total_tokens": len(generated),
                "elapsed_s": round(elapsed, 4),
                "tok_s": round(len(generated) / max(elapsed, 1e-6), 2),
                "tokens_per_step": 1.0,
            }

        elapsed = time.perf_counter() - t0
        return GenerationResult(
            mode="baseline",
            tokens=generated,
            text=self._decode_piece(generated),
            num_tokens=len(generated),
            steps=steps,
            tokens_per_step=1.0,
            draft_accept_rate=None,
            elapsed_s=round(elapsed, 4),
            tok_s=round(len(generated) / max(elapsed, 1e-6), 2),
            sha256_tokens=hash_token_ids(generated),
        )

    def _draft_chain_fast(
        self, head_kind: str, last_h: mx.array, t1: int, k: int, need_margin: bool = False
    ) -> tuple[list[int], list[float]]:
        """Draft k tokens with ZERO fp32 vocab casts and ZERO logsumexp overhead.

        When `need_margin=True`, computes fast fp16 top1-top2 logit margin per head (~0.1 ms)
        instead of a full 151,936-element fp32 logsumexp (~16 ms!).
        """
        if head_kind in ("medusa", "hydra-parallel"):
            if head_kind == "medusa":
                if self.medusa is None:
                    raise RuntimeError("Medusa weights are not loaded.")
                h_list = self.medusa.predict_hidden(last_h, active_heads=k)
            else:
                if self.hydra_parallel is None:
                    raise RuntimeError("Hydra-Parallel weights are not loaded.")
                t1_emb = self.model.model.embed_tokens(mx.array([t1], dtype=mx.int32))
                h_list = self.hydra_parallel.predict_hidden(last_h, t1_emb, active_heads=k)

            stacked = mx.stack(h_list, axis=0)  # [k, 1, H]
            logits = self.project_logits(stacked)[:, 0, :]  # [k, V] in fp16
            if not need_margin:
                drafts_mx = mx.argmax(logits, axis=-1)
                return [int(x) for x in drafts_mx.tolist()], []
            # Fast fp16 top-2 margin via topk (no fp32 cast, no exp/logsumexp!)
            top2_vals = mx.topk(logits, 2, axis=-1)  # [k, 2]
            margins_mx = mx.abs(top2_vals[:, 0] - top2_vals[:, 1])
            drafts_mx = mx.argmax(logits, axis=-1)
            mx.eval(drafts_mx, margins_mx)
            return [int(x) for x in drafts_mx.tolist()], [float(m) for m in margins_mx.tolist()]

        if head_kind == "hydra":
            if self.hydra is None:
                raise RuntimeError("Hydra weights are not loaded.")
            state = last_h
            curr_tok = mx.array([t1], dtype=mx.int32)
            draft_arrays: list[mx.array] = []
            margin_arrays: list[mx.array] = []
            k_use = min(k, self.hydra.num_heads)
            for idx in range(k_use):
                emb = self.model.model.embed_tokens(curr_tok)
                state, h_out = self.hydra.step(idx, state, emb)
                lg = self.project_logits(h_out)  # [1, V]
                curr_tok = mx.argmax(lg, axis=-1).astype(mx.int32)
                draft_arrays.append(curr_tok)
                if need_margin:
                    t2 = mx.topk(lg[0], 2, axis=-1)
                    margin_arrays.append(mx.abs(t2[0] - t2[1]).reshape((1,)))
            d_all = mx.concatenate(draft_arrays, axis=0)
            if not need_margin:
                return [int(x) for x in d_all.tolist()], []
            m_all = mx.concatenate(margin_arrays, axis=0)
            mx.eval(d_all, m_all)
            return [int(x) for x in d_all.tolist()], [float(m) for m in m_all.tolist()]

        raise ValueError(f"Unsupported head_kind: {head_kind!r}")

    def _draft_chain_tokens(self, head_kind: str, last_h: mx.array, t1: int, k: int) -> list[int]:
        drafts, _ = self._draft_chain_fast(head_kind, last_h, t1, k, need_margin=False)
        return drafts

    def _stream_chain(
        self,
        user_prompt: str,
        head_kind: str,
        max_new_tokens: int,
        num_drafts: int,
        system_prompt: str,
        adaptive: bool = False,
    ) -> Generator[dict[str, Any], None, GenerationResult]:
        ids = self.encode_prompt(user_prompt, system_prompt)
        cache = make_prompt_cache(self.model)

        h = self.model.model(ids, cache=cache)
        past_len = cache[0].offset
        last_h = h[0, -1:, :]  # [1, H]
        first_lg = self.project_logits(last_h)[0]
        t1 = int(mx.argmax(first_lg, axis=-1).item())
        base_margin = 2.0
        if adaptive:
            t2 = mx.topk(first_lg, 2, axis=-1)
            base_margin = float(mx.abs(t2[0] - t2[1]).item())

        t0 = time.perf_counter()
        generated: list[int] = []
        steps = 0
        total_drafted = 0
        total_accepted = 0
        mode_name = f"{head_kind}-adaptive" if adaptive else f"{head_kind}-chain"

        while len(generated) < max_new_tokens:
            if t1 in self.eos_ids:
                generated.append(t1)
                break

            # Ultra-fast fp16 logit-margin gate (0.05 ms vs 16 ms logsumexp!):
            # Margin < 0.8 means top1/top2 are nearly tied -> skip drafting cleanly!
            if adaptive and base_margin < 0.8:
                drafts: list[int] = []
            else:
                raw_drafts, margins = self._draft_chain_fast(
                    head_kind, last_h, t1, num_drafts, need_margin=adaptive
                )
                if adaptive:
                    # Margin thresholds matching M4 Metal batch-2/3/4/5 latency curve
                    thresholds = (0.45, 0.65, 1.10, 1.40)
                    keep = 0
                    for i, mg in enumerate(margins):
                        if mg >= thresholds[min(i, len(thresholds) - 1)]:
                            keep += 1
                        else:
                            break
                    drafts = raw_drafts[:keep]
                else:
                    drafts = raw_drafts

            cand = [t1, *drafts]
            step_in = mx.array([cand], dtype=mx.int32)

            out_h = self.model.model(step_in, cache=cache)
            out_logits = self.project_logits(out_h[0])  # [1+K, V]
            step_preds = [int(x) for x in mx.argmax(out_logits, axis=-1).tolist()]
            steps += 1
            total_drafted += len(drafts)

            n_accept = 0
            for i, d_tok in enumerate(drafts):
                if d_tok == step_preds[i]:
                    n_accept += 1
                else:
                    break
            total_accepted += n_accept

            acc_drafts = drafts[:n_accept]
            rej_drafts = drafts[n_accept:]
            emitted = [t1, *acc_drafts]

            clipped: list[int] = []
            hit_stop = False
            for tok in emitted:
                clipped.append(tok)
                generated.append(tok)
                if tok in self.eos_ids or len(generated) >= max_new_tokens:
                    hit_stop = True
                    break

            elapsed = time.perf_counter() - t0
            yield {
                "event": "step",
                "mode": mode_name,
                "step": steps,
                "base_token": clipped[0],
                "accepted_drafts": clipped[1:],
                "rejected_drafts": rej_drafts,
                "drafted_k": len(drafts),
                "base_margin": round(base_margin, 2),
                "base_text": self._decode_piece([clipped[0]]),
                "draft_texts": [self._decode_piece([t]) for t in clipped[1:]],
                "total_tokens": len(generated),
                "elapsed_s": round(elapsed, 4),
                "tok_s": round(len(generated) / max(elapsed, 1e-6), 2),
                "tokens_per_step": round(len(generated) / max(steps, 1), 3),
            }

            if hit_stop:
                break

            past_len += 1 + n_accept
            for c in cache:
                c.offset = past_len
            t1 = step_preds[n_accept]
            if adaptive:
                t2 = mx.topk(out_logits[n_accept], 2, axis=-1)
                base_margin = float(mx.abs(t2[0] - t2[1]).item())
            last_h = out_h[0, n_accept : n_accept + 1, :]

        elapsed = time.perf_counter() - t0
        return GenerationResult(
            mode=mode_name,
            tokens=generated,
            text=self._decode_piece(generated),
            num_tokens=len(generated),
            steps=steps,
            tokens_per_step=round(len(generated) / max(steps, 1), 3),
            draft_accept_rate=round(total_accepted / max(total_drafted, 1), 4),
            elapsed_s=round(elapsed, 4),
            tok_s=round(len(generated) / max(elapsed, 1e-6), 2),
            sha256_tokens=hash_token_ids(generated),
        )

    def _draft_tree_tokens(self, head_kind: str, last_h: mx.array, t1: int) -> list[int]:
        """Populate the 10-node tree tokens for Medusa (parallel) or Hydra (branch-conditioned)."""
        if head_kind in ("medusa", "hydra-parallel"):
            if head_kind == "medusa":
                if self.medusa is None:
                    raise RuntimeError("Medusa weights are not loaded.")
                h_list = self.medusa.predict_hidden(last_h, active_heads=4)
            else:
                if self.hydra_parallel is None:
                    raise RuntimeError("Hydra-Parallel weights are not loaded.")
                t1_emb = self.model.model.embed_tokens(mx.array([t1], dtype=mx.int32))
                h_list = self.hydra_parallel.predict_hidden(last_h, t1_emb, active_heads=4)
            stacked = mx.stack(h_list, axis=0)  # [4, 1, H]
            logits = self.project_logits(stacked)[:, 0, :]  # [4, V]
            top_ids: list[list[int]] = []
            for k in range(4):
                row = logits[k]
                idx = mx.argpartition(row, kth=-2)[-2:]
                vals = row[idx]
                order = mx.argsort(vals)[::-1]
                top_ids.append([int(x) for x in idx[order].tolist()])
            tree_tokens = [t1]
            for p in self.tree_paths[1:]:
                tree_tokens.append(top_ids[len(p) - 1][p[-1]])
            return tree_tokens

        if head_kind == "hydra":
            if self.hydra is None:
                raise RuntimeError("Hydra weights are not loaded.")

            def top2_mx(lg_row: mx.array) -> mx.array:
                idx = mx.argpartition(lg_row, kth=-2)[-2:]
                vals = lg_row[idx]
                order = mx.argsort(vals)[::-1]
                return idx[order].astype(mx.int32)  # [2]

            # Entire 10-node Hydra tree built on Metal GPU with ONE single sync at the end!
            t1_mx = mx.array([t1], dtype=mx.int32)
            s0, h0 = self.hydra.step(0, last_h, self.model.model.embed_tokens(t1_mx))
            t_12 = top2_mx(self.project_logits(h0)[0])  # [t_1, t_2]

            s0_2 = mx.concatenate([s0, s0], axis=0)
            s1_2, h1_2 = self.hydra.step(1, s0_2, self.model.model.embed_tokens(t_12))
            lg1_2 = self.project_logits(h1_2)
            t_34 = top2_mx(lg1_2[0])  # [t_3, t_4]
            t_5 = mx.argmax(lg1_2[1:2], axis=-1).astype(mx.int32)  # [1]

            s1_34 = mx.concatenate([s1_2[0:1], s1_2[0:1]], axis=0)
            s2_2, h2_2 = self.hydra.step(2, s1_34, self.model.model.embed_tokens(t_34))
            lg2_2 = self.project_logits(h2_2)
            t_67 = top2_mx(lg2_2[0])  # [t_6, t_7]
            t_8 = mx.argmax(lg2_2[1:2], axis=-1).astype(mx.int32)  # [1]

            _, h3 = self.hydra.step(3, s2_2[0:1], self.model.model.embed_tokens(t_67[0:1]))
            t_9 = mx.argmax(self.project_logits(h3), axis=-1).astype(mx.int32)  # [1]

            all_nodes = mx.concatenate([t1_mx, t_12, t_34, t_5, t_67, t_8, t_9], axis=0)
            return [int(x) for x in all_nodes.tolist()]

        raise ValueError(f"Unsupported head_kind: {head_kind!r}")

    def _stream_tree(
        self,
        user_prompt: str,
        head_kind: str,
        max_new_tokens: int,
        system_prompt: str,
    ) -> Generator[dict[str, Any], None, GenerationResult]:
        ids = self.encode_prompt(user_prompt, system_prompt)
        cache = make_prompt_cache(self.model)

        h = self.model.model(ids, cache=cache)
        past_len = cache[0].offset
        last_h = h[0, -1:, :]
        t1 = int(mx.argmax(self.project_logits(last_h)[0], axis=-1).item())

        t0 = time.perf_counter()
        generated: list[int] = []
        steps = 0
        total_accepted_drafts = 0
        mode_name = f"{head_kind}-tree"

        while len(generated) < max_new_tokens:
            if t1 in self.eos_ids:
                generated.append(t1)
                break

            tree_tokens = self._draft_tree_tokens(head_kind, last_h, t1)
            step_in = mx.array([tree_tokens], dtype=mx.int32)
            positions = past_len + self.tree_depths_mx

            out_h = qwen2_tree_forward(
                self.model, step_in, positions, self.tree_bool_mask, cache, self.inv_freq
            )
            out_logits = self.project_logits(out_h[0])  # [10, V]
            step_preds = [int(x) for x in mx.argmax(out_logits, axis=-1).tolist()]
            steps += 1

            curr = 0
            accepted_nodes = [0]
            emitted = [tree_tokens[0]]
            while True:
                target_next = step_preds[curr]
                matched = None
                for ch in self.tree_children[curr]:
                    if tree_tokens[ch] == target_next:
                        matched = ch
                        break
                if matched is None:
                    break
                curr = matched
                accepted_nodes.append(curr)
                emitted.append(tree_tokens[curr])

            total_accepted_drafts += len(accepted_nodes) - 1

            clipped: list[int] = []
            hit_stop = False
            for tok in emitted:
                clipped.append(tok)
                generated.append(tok)
                if tok in self.eos_ids or len(generated) >= max_new_tokens:
                    hit_stop = True
                    break

            elapsed = time.perf_counter() - t0
            yield {
                "event": "step",
                "mode": mode_name,
                "step": steps,
                "base_token": clipped[0],
                "accepted_drafts": clipped[1:],
                "rejected_drafts": [],
                "base_text": self._decode_piece([clipped[0]]),
                "draft_texts": [self._decode_piece([t]) for t in clipped[1:]],
                "accepted_tree_nodes": accepted_nodes,
                "total_tokens": len(generated),
                "elapsed_s": round(elapsed, 4),
                "tok_s": round(len(generated) / max(elapsed, 1e-6), 2),
                "tokens_per_step": round(len(generated) / max(steps, 1), 3),
            }

            if hit_stop:
                break

            compact_kv_cache_after_tree(cache, past_len, accepted_nodes)
            past_len += len(accepted_nodes)
            last_node = accepted_nodes[-1]
            t1 = step_preds[last_node]
            last_h = out_h[0, last_node : last_node + 1, :]

        elapsed = time.perf_counter() - t0
        return GenerationResult(
            mode=mode_name,
            tokens=generated,
            text=self._decode_piece(generated),
            num_tokens=len(generated),
            steps=steps,
            tokens_per_step=round(len(generated) / max(steps, 1), 3),
            draft_accept_rate=round(total_accepted_drafts / max(steps * 4, 1), 4),
            elapsed_s=round(elapsed, 4),
            tok_s=round(len(generated) / max(elapsed, 1e-6), 2),
            sha256_tokens=hash_token_ids(generated),
        )
