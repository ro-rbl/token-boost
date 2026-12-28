#!/usr/bin/env python3
"""Local orchestrator: start Colab T4 -> train Medusa & Hydra for Qwen2.5-3B -> download verified safetensors -> stop VM."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
COLAB_SCRIPT = ROOT / "colab" / "train_qwen3b_heads.py"
REMOTE_OUT = "/content/token_boost_out"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[colab-orch {ts} UTC] {msg}", flush=True)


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
    log(f"{label}: {' '.join(cmd)}")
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
        proc = subprocess.run(
            [colab_bin, "download", "-s", session, remote_path, str(local_path)],
            check=False,
        )
        if proc.returncode == 0 and local_path.is_file():
            if expected_sha256 is None or sha256_file(local_path) == expected_sha256:
                return
            log(f"SHA-256 mismatch on {local_path.name} (attempt {attempt}/{retries})")
            local_path.unlink(missing_ok=True)
        else:
            log(f"Download failed rc={proc.returncode} on {local_path.name} (attempt {attempt}/{retries})")
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download {remote_path} after {retries} attempts")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and download Medusa & Hydra 3B heads from Colab T4.")
    parser.add_argument("--session", default="token-boost-3b", help="Colab session name")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--code-prompts", type=int, default=300)
    parser.add_argument("--general-prompts", type=int, default=300)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args(argv)

    colab_bin = find_colab_bin()
    weights_dir = ROOT / "weights"
    results_dir = ROOT / "results"
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_succeeded = args.download_only
    download_succeeded = False
    try:
        if not args.download_only:
            run_step([colab_bin, "new", "-s", args.session, "--gpu", "T4"], "1/4 Start Colab T4")
            run_step(
                [
                    colab_bin,
                    "exec",
                    "-s",
                    args.session,
                    "--timeout",
                    "0",
                    "--env",
                    f"TOKEN_BOOST_EPOCHS={args.epochs}",
                    "--env",
                    f"TOKEN_BOOST_CODE_PROMPTS={args.code_prompts}",
                    "--env",
                    f"TOKEN_BOOST_GENERAL_PROMPTS={args.general_prompts}",
                    "-f",
                    str(COLAB_SCRIPT),
                ],
                "2/4 Train Medusa & Hydra heads on Colab T4",
            )
            train_succeeded = True

        log("3/4 Downloading train_metrics.json...")
        metrics_local = results_dir / "colab_3b_train_metrics.json"
        download_verified(colab_bin, args.session, f"{REMOTE_OUT}/train_metrics.json", metrics_local)
        metrics = json.loads(metrics_local.read_text(encoding="utf-8"))

        log("4/4 Downloading & SHA-256 verifying chunked Medusa and Hydra safetensors...")
        for key in ("medusa", "hydra"):
            art = metrics[key]["artifact"]
            dest = weights_dir / art["filename"]
            chunks = art.get("chunks")
            if chunks:
                tmp_dir = weights_dir / f".{key}_chunks"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_out = dest.with_suffix(".safetensors.tmp")
                with tmp_out.open("wb") as dst:
                    for c in chunks:
                        part_local = tmp_dir / c["name"]
                        download_verified(
                            colab_bin,
                            args.session,
                            c["remote_path"],
                            part_local,
                            expected_sha256=c["sha256"],
                        )
                        dst.write(part_local.read_bytes())
                got_sha = sha256_file(tmp_out)
                if got_sha != art["sha256"]:
                    tmp_out.unlink(missing_ok=True)
                    raise ValueError(f"Reassembled {dest.name} SHA mismatch: {got_sha} != {art['sha256']}")
                tmp_out.replace(dest)
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                download_verified(
                    colab_bin,
                    args.session,
                    art["path"],
                    dest,
                    expected_sha256=art["sha256"],
                )
            log(f"Verified {dest.name} ({art['mb']} MB, sha256={art['sha256'][:12]}...)")

        download_succeeded = True
        log("ALL WEIGHTS DOWNLOADED AND VERIFIED!")
    finally:
        if (not train_succeeded) or download_succeeded:
            log(f"Stopping Colab session {args.session!r}...")
            subprocess.run([colab_bin, "stop", "-s", args.session], check=False)
        else:
            log(f"Keeping Colab session {args.session!r} alive for --download-only resume!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
