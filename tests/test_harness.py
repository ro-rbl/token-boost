"""Unit tests for token-boost harness (Ollama blob resolver, parser, prompt suite, and exact match)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from token_boost.ollama_blobs import parse_model_ref, resolve_ollama_gguf
from token_boost.prompts import BENCHMARK_PROMPTS, format_chatml
from token_boost.report import extract_medusa_json_from_log
from token_boost.spec_bench import compute_text_match, parse_llama_metrics, strip_prompt_echo


class TestTokenBoostHarness(unittest.TestCase):
    def test_parse_model_ref(self) -> None:
        self.assertEqual(
            parse_model_ref("qwen3:8b"),
            ("registry.ollama.ai", "library/qwen3", "8b"),
        )
        self.assertEqual(
            parse_model_ref("qwen2.5-coder:14b"),
            ("registry.ollama.ai", "library/qwen2.5-coder", "14b"),
        )
        self.assertEqual(
            parse_model_ref("hf.co/bartowski/Qwen_Qwen3-4B-GGUF:Q8_0"),
            ("hf.co", "bartowski/Qwen_Qwen3-4B-GGUF", "Q8_0"),
        )

    def test_resolve_ollama_gguf_mock_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            digest = "sha256:abcdef123456"
            blob = root / "blobs" / "sha256-abcdef123456"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"GGUF_FAKE_DATA")

            manifest = root / "manifests" / "registry.ollama.ai" / "library" / "tiny" / "1b"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps(
                    {
                        "layers": [
                            {
                                "mediaType": "application/vnd.ollama.image.model",
                                "digest": digest,
                                "size": 14,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            resolved = resolve_ollama_gguf("tiny:1b", ollama_root=root)
            self.assertEqual(resolved.blob_path, blob)
            self.assertEqual(resolved.size_bytes, 14)

    def test_resolve_real_local_models(self) -> None:
        for ref in ("qwen3:8b", "qwen3:0.6b", "qwen2.5-coder:14b", "qwen2.5-coder:1.5b"):
            resolved = resolve_ollama_gguf(ref)
            self.assertTrue(resolved.blob_path.is_file(), f"Missing blob for {ref}")
            self.assertGreater(resolved.size_bytes, 100_000_000)

    def test_parse_llama_metrics_speculative(self) -> None:
        sample_stderr = """
encoded   42 tokens in    0.150 seconds, speed:  280.000 t/s
decoded  160 tokens in    3.200 seconds, speed:   50.000 t/s

n_draft   = 8
n_predict = 160
n_drafted = 140
n_accept  = 112
accept    = 80.000%
"""
        parsed = parse_llama_metrics(sample_stderr)
        self.assertEqual(parsed["n_decoded"], 160)
        self.assertAlmostEqual(parsed["reported_tok_s"], 50.0)
        self.assertEqual(parsed["n_drafted"], 140)
        self.assertEqual(parsed["n_accepted"], 112)
        self.assertAlmostEqual(parsed["accept_rate_pct"], 80.0)
        self.assertAlmostEqual(parsed["tokens_per_step"], round(160 / (160 - 112), 3))

    def test_parse_llama_metrics_eval_time_fallback(self) -> None:
        sample_stderr = """
llama_perf_context_print: prompt eval time =     120.00 ms /    30 tokens (    4.00 ms per token,   250.00 tokens per second)
llama_perf_context_print:        eval time =    4000.00 ms /   100 runs   (   40.00 ms per token,    25.00 tokens per second)
"""
        parsed = parse_llama_metrics(sample_stderr)
        self.assertEqual(parsed["n_decoded"], 100)
        self.assertAlmostEqual(parsed["reported_tok_s"], 25.0)

    def test_compute_text_match(self) -> None:
        self.assertEqual(compute_text_match("def f():\n    return 1\n", "def f():\n    return 1"), (True, 1.0))
        exact, ratio = compute_text_match("abcdef", "abcxyz")
        self.assertFalse(exact)
        self.assertAlmostEqual(ratio, 0.5)

    def test_prompts_suite_complete(self) -> None:
        self.assertEqual(len(BENCHMARK_PROMPTS), 8)
        ids = {p.id for p in BENCHMARK_PROMPTS}
        self.assertEqual(len(ids), 8)
        rendered = format_chatml("hello", disable_qwen3_think=True)
        self.assertIn("<think>\n</think>\n", rendered)

    def test_strip_prompt_echo(self) -> None:
        prompt = format_chatml("hi", disable_qwen3_think=True)
        out = prompt + "def foo():\n    return 1\n"
        self.assertEqual(strip_prompt_echo(out, prompt), "def foo():\n    return 1\n")

    def test_extract_medusa_json_from_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_p = Path(tmp) / "run.log"
            out_p = Path(tmp) / "out.json"
            log_p.write_text(
                "noise\nMEDUSA_SUMMARY_JSON_START\n{\"ok\": true, \"speedup\": 1.85}\nMEDUSA_SUMMARY_JSON_END\ntail\n",
                encoding="utf-8",
            )
            data = extract_medusa_json_from_log(log_p, out_p)
            self.assertEqual(data, {"ok": True, "speedup": 1.85})
            self.assertTrue(out_p.is_file())


if __name__ == "__main__":
    unittest.main()
