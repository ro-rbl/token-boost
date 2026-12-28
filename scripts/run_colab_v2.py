#!/usr/bin/env python3
"""Local orchestrator for TokenBoost V2 scaled Colab T4 training (Hydra-Parallel + Medusa v2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
COLAB_SCRIPT = ROOT / "colab" / "train_v2_hydra_parallel.py"
REMOTE_OUT = "/content/token_boost_v2"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[colab-v2 {ts} UTC] {msg}", flush=True)


def find_colab_bin() -> str:
    found = shutil.which("colab")
    if found:
        return found
    cand = Path.home() / ".local" / "bin" / "colab"
    if cand.is_file():
        return str(cand)
    raise FileNotFoundError("Could not find `colab` CLI.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_step(cmd: Sequence[str], label: str) -> None:
    log(f"{label}...")
    proc = subprocess.run(list(cmd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def download_verified(
    colab_bin: str,
    session: str,
    remote_path: str,
    local_path: Path,
    expected_sha256: str | None = None,
    retries: int = 3,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        proc = subprocess.run([colab_bin, "download", "-s", session, remote_path, str(local_path)], check=False)
        if proc.returncode == 0 and local_path.is_file():
            if expected_sha256 is None or sha256_file(local_path) == expected_sha256:
                return
            local_path.unlink(missing_ok=True)
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed downloading {remote_path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="token-boost-v2")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--code-prompts", type=int, default=750)
    parser.add_argument("--general-prompts", type=int, default=750)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args(argv)

    colab_bin = find_colab_bin()
    weights_dir = ROOT / "weights"
    results_dir = ROOT / "results"
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_ok = args.download_only
    dl_ok = False
    try:
        if not args.download_only:
            run_step([colab_bin, "new", "-s", args.session, "--gpu", "T4"], "1/4 Start Colab T4")
            run_step(
                [
                    colab_bin, "exec", "-s", args.session, "--timeout", "0",
                    "--env", f"TOKEN_BOOST_EPOCHS={args.epochs}",
                    "--env", f"TOKEN_BOOST_CODE_PROMPTS={args.code_prompts}",
                    "--env", f"TOKEN_BOOST_GENERAL_PROMPTS={args.general_prompts}",
                    "-f", str(COLAB_SCRIPT),
                ],
                "2/4 Train V2 Hydra-Parallel + Medusa v2 (~240k tokens)",
            )
            train_ok = True

        log("3/4 Downloading train_v2_metrics.json...")
        metrics_local = results_dir / "colab_v2_train_metrics.json"
        download_verified(colab_bin, args.session, f"{REMOTE_OUT}/train_v2_metrics.json", metrics_local)
        metrics = json.loads(metrics_local.read_text(encoding="utf-8"))

        log("4/4 Downloading chunked verified safetensors...")
        for key in ("hydra_parallel", "medusa_v2"):
            art = metrics[key]["artifact"]
            dest = weights_dir / art["filename"]
            tmp_dir = weights_dir / f".{key}_chunks"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_out = dest.with_suffix(".safetensors.tmp")
            with tmp_out.open("wb") as dst:
                for c in art["chunks"]:
                    pl = tmp_dir / c["name"]
                    download_verified(colab_bin, args.session, c["remote_path"], pl, expected_sha256=c["sha256"])
                    dst.write(pl.read_bytes())
            got_sha = sha256_file(tmp_out)
            if got_sha != art["sha256"]:
                tmp_out.unlink(missing_ok=True)
                raise ValueError(f"SHA mismatch for {dest.name}")
            tmp_out.replace(dest)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            log(f"Verified {dest.name} ({art['mb']} MB, sha256={art['sha256'][:12]}...)")

        dl_ok = True
        log("V2 WEIGHTS READY!")
    finally:
        if (not train_ok) or dl_ok:
            log(f"Stopping Colab session {args.session!r}...")
            subprocess.run([colab_bin, "stop", "-s", args.session], check=False)
        else:
            log(f"Keeping session {args.session!r} alive for --download-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
