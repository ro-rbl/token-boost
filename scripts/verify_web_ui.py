#!/usr/bin/env python3
"""Live end-to-end verification (webverify) of TokenBoost FastAPI app + real Headless Chrome UI."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
SHOT_DIR = ROOT / "docs" / "screenshots"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_health(base_url: str, timeout_s: float = 20.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("Server did not become healthy in time.")


def main() -> int:
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    SHOT_DIR.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [
            str(ROOT / ".venv" / "bin" / "uvicorn"),
            "token_boost.web_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    checks: list[tuple[str, str, str, str]] = []
    try:
        health = wait_for_health(base_url)
        checks.append((
            "GET /api/health",
            "status==ok & V2 weights detected",
            "PASS" if health.get("status") == "ok" and health.get("hydra_parallel_trained_weights") else "FAIL",
            f"medusa={health.get('medusa_mb')}MB hydra_par={health.get('hydra_parallel_mb')}MB",
        ))

        with urllib.request.urlopen(f"{base_url}/api/benchmarks", timeout=5.0) as r:
            bench = json.loads(r.read().decode("utf-8"))
        has_all = all(bench.get(k) is not None for k in ("t4_3b", "m4_mlx", "colab_v2_train", "m4_llamacpp"))
        checks.append((
            "GET /api/benchmarks",
            "All 4 benchmark datasets loaded",
            "PASS" if has_all else "FAIL",
            f"keys_present={[k for k, v in bench.items() if v is not None]}",
        ))

        # Live SSE Race on M4 Metal
        race_url = (
            f"{base_url}/api/race?"
            "prompt=Write+a+concise+Python+function+is_palindrome(s).&"
            "boost_mode=hydra-parallel-chain&num_drafts=2&max_tokens=48"
        )
        race_complete = None
        step_events = 0
        with urllib.request.urlopen(race_url, timeout=90.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev.get("event") == "step":
                    step_events += 1
                elif ev.get("event") == "race_complete":
                    race_complete = ev
                    break
        race_ok = (
            race_complete is not None
            and race_complete.get("exact_match") is True
            and race_complete.get("tokens_per_step", 0) > 1.0
        )
        checks.append((
            "GET /api/race (Live M4 Metal SSE)",
            "exact_match==True & tokens_per_step>1.0",
            "PASS" if race_ok else "FAIL",
            json.dumps(race_complete) if race_complete else "No race_complete received",
        ))

        # Real Headless Chrome DOM + Breakpoint Screenshots (375, 768, 1280)
        if CHROME.is_file():
            dom_proc = subprocess.run(
                [
                    str(CHROME),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--virtual-time-budget=4500",
                    "--dump-dom",
                    base_url,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            dom = dom_proc.stdout
            hydrated_ok = (
                "V2 Weights Loaded" in dom
                and "[Code] Python Rate Limiter" in dom
                and "hydra-par-v2" in dom
                and "Loading benchmark" not in dom
            )
            checks.append((
                "Headless Chrome DOM hydration",
                "Weights pill + presets + live benchmark tables rendered",
                "PASS" if hydrated_ok else "FAIL",
                f"dom_len={len(dom)} has_v2={'V2 Weights Loaded' in dom} has_t4={'hydra-par-v2' in dom}",
            ))

            for w, h, name in [(375, 812, "mobile_375.png"), (768, 1024, "tablet_768.png"), (1280, 900, "desktop_1280.png")]:
                shot = SHOT_DIR / name
                sp = subprocess.run(
                    [
                        str(CHROME),
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        f"--window-size={w},{h}",
                        "--virtual-time-budget=4000",
                        f"--screenshot={shot}",
                        base_url,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                ok = sp.returncode == 0 and shot.is_file() and shot.stat().st_size > 10_000
                checks.append((
                    f"Chrome Screenshot {w}x{h}",
                    f"{name} rendered (>10 KB)",
                    "PASS" if ok else "FAIL",
                    f"bytes={shot.stat().st_size if shot.is_file() else 0}",
                ))
        else:
            checks.append(("Headless Chrome", "Chrome binary present", "FAIL", "Not found"))

        print("\n| Check | Asserted | Result | Evidence |")
        print("|---|---|---|---|")
        all_pass = True
        for chk, asrt, res, ev in checks:
            print(f"| {chk} | {asrt} | {res} | `{ev}` |")
            if res != "PASS":
                all_pass = False

        print("\n" + ("UI VERIFIED" if all_pass else "FAILED — see failing row(s) above"))
        return 0 if all_pass else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
