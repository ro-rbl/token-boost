"""Unit & API tests for TokenBoost MLX engine, tree topology, and FastAPI web dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from token_boost.mlx_engine import (
    MLXHydraHeads,
    MLXHydraParallelHeads,
    MLXMedusaHeads,
    build_compact_tree_spec,
    build_tree_ancestor_mask,
    hash_token_ids,
)
from token_boost.web_app import app


def test_compact_tree_spec_valid() -> None:
    paths, parents, depths, children = build_compact_tree_spec()
    assert len(paths) == 10
    assert parents[0] == -1
    assert depths[0] == 0
    assert max(depths) == 4
    # Every non-root node has depth = parent depth + 1
    for i in range(1, len(paths)):
        p = parents[i]
        assert 0 <= p < i
        assert depths[i] == depths[p] + 1
        assert i in children[p]


def test_tree_ancestor_mask_causal() -> None:
    _, parents, _, _ = build_compact_tree_spec()
    mask = build_tree_ancestor_mask(parents).tolist()
    n = len(parents)
    for i in range(n):
        assert mask[i][i] is True
        assert mask[i][0] is True  # every node descends from root
        for j in range(i + 1, n):
            assert mask[i][j] is False  # strictly causal topological ordering
    # Siblings (node 1 and node 2) must NOT attend to each other!
    assert mask[1][2] is False
    assert mask[2][1] is False


def test_zero_init_medusa_and_hydra_shapes() -> None:
    import mlx.core as mx

    h = mx.random.normal((1, 256)).astype(mx.float16)
    e = mx.random.normal((1, 256)).astype(mx.float16)
    med = MLXMedusaHeads.zero_init(hidden_size=256, num_heads=4, num_layers=2, quantize_4bit=True)
    outs = med.predict_hidden(h, active_heads=3)
    assert len(outs) == 3
    assert outs[0].shape == (1, 256)

    hyd = MLXHydraHeads.zero_init(hidden_size=256, num_heads=4, bottleneck=128)
    s, ho = hyd.step(0, h, e)
    assert s.shape == (1, 256)
    assert ho.shape == (1, 256)

    hp = MLXHydraParallelHeads.zero_init(hidden_size=256, num_heads=4, bottleneck=128, num_layers=2)
    hp_outs = hp.predict_hidden(h, e, active_heads=4)
    assert len(hp_outs) == 4
    assert hp_outs[0].shape == (1, 256)


def test_hash_token_ids_deterministic() -> None:
    assert hash_token_ids([1, 2, 3]) == hash_token_ids([1, 2, 3])
    assert hash_token_ids([1, 2, 3]) != hash_token_ids([1, 2, 4])


def test_web_app_routes() -> None:
    client = TestClient(app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "TokenBoost" in r_idx.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) == 6

    r_bench = client.get("/api/benchmarks")
    assert r_bench.status_code == 200
    assert "m4_llamacpp" in r_bench.json()

    r_bad = client.get("/api/race", params={"prompt": "hi", "boost_mode": "invalid-mode"})
    assert r_bad.status_code == 400
