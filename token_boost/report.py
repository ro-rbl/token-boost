#!/usr/bin/env python3
"""Parse Colab T4 Medusa JSON + local M4 llama.cpp speculative JSON into COMPARISON.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def extract_medusa_json_from_log(log_path: Path, out_json: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8")
    start_marker = "MEDUSA_SUMMARY_JSON_START"
    end_marker = "MEDUSA_SUMMARY_JSON_END"
    s_idx = text.rfind(start_marker)
    e_idx = text.rfind(end_marker)
    if s_idx == -1 or e_idx == -1 or e_idx <= s_idx:
        raise ValueError(f"Could not find MEDUSA_SUMMARY_JSON markers in {log_path}")
    raw = text[s_idx + len(start_marker) : e_idx].strip()
    data = json.loads(raw)
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def main() -> int:
    results_dir = ROOT / "results"
    log_path = results_dir / "colab_medusa_run.log"
    medusa_json = results_dir / "colab_medusa_results.json"
    if log_path.is_file() and not medusa_json.is_file():
        extract_medusa_json_from_log(log_path, medusa_json)
        print(f"Extracted {medusa_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
