"""Resolve locally installed Ollama models to their underlying GGUF blob paths.

Reusing Ollama's GGUF blobs directly avoids duplicating multi-gigabyte model files on disk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OLLAMA_ROOT = Path.home() / ".ollama" / "models"


@dataclass(frozen=True)
class OllamaModelBlob:
    model_ref: str
    blob_path: Path
    size_bytes: int
    digest: str

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024**3)


def parse_model_ref(model_ref: str) -> tuple[str, str, str]:
    """Parse an Ollama reference like 'qwen3:8b' into (registry, repo, tag)."""
    ref = model_ref.strip()
    if ":" in ref:
        name_part, tag = ref.rsplit(":", 1)
    else:
        name_part, tag = ref, "latest"

    parts = name_part.split("/")
    if len(parts) == 1:
        return ("registry.ollama.ai", f"library/{parts[0]}", tag)
    if len(parts) == 2:
        return ("registry.ollama.ai", f"{parts[0]}/{parts[1]}", tag)
    return (parts[0], "/".join(parts[1:]), tag)


def resolve_ollama_gguf(
    model_ref: str,
    ollama_root: Path = DEFAULT_OLLAMA_ROOT,
) -> OllamaModelBlob:
    """Locate the GGUF blob file for an already-pulled Ollama model."""
    registry, repo, tag = parse_model_ref(model_ref)
    manifest_path = ollama_root / "manifests" / registry / repo / tag
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Ollama manifest not found for {model_ref!r} at {manifest_path}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = str(layer["digest"])
            blob_name = digest.replace(":", "-")
            blob_path = ollama_root / "blobs" / blob_name
            if not blob_path.is_file():
                raise FileNotFoundError(
                    f"Ollama GGUF blob missing for {model_ref!r}: {blob_path}"
                )
            return OllamaModelBlob(
                model_ref=model_ref,
                blob_path=blob_path,
                size_bytes=int(layer.get("size", blob_path.stat().st_size)),
                digest=digest,
            )

    raise ValueError(f"No model layer found in Ollama manifest for {model_ref!r}")
