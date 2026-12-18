from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

from idextract.exceptions import ModelUnavailableError


def default_manifest_path() -> Path:
    cwd_manifest = Path("models/manifest.json")
    if cwd_manifest.exists():
        return cwd_manifest
    return Path(__file__).resolve().parents[3] / "models" / "manifest.json"


def load_manifest(path: str | Path = "models/manifest.json") -> dict[str, object]:
    manifest_path = default_manifest_path() if str(path) == "models/manifest.json" else Path(path)
    if not manifest_path.exists():
        return {"models": []}
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        return {"models": []}
    return cast(dict[str, object], data)


def find_model(name: str, manifest: dict[str, object] | None = None) -> dict[str, Any]:
    loaded = manifest or load_manifest()
    models = loaded.get("models", [])
    if not isinstance(models, list):
        raise ModelUnavailableError("Model manifest has invalid `models` shape.")
    for model in models:
        if isinstance(model, dict) and model.get("name") == name:
            return cast(dict[str, Any], model)
    raise ModelUnavailableError(f"Required model is missing from manifest: {name}.")


def resolve_model_dir(name: str, manifest: dict[str, object] | None = None) -> Path:
    model = find_model(name, manifest)
    path = model.get("path")
    if not isinstance(path, str):
        raise ModelUnavailableError(f"Model path is invalid for {name}.")
    model_dir = Path(path)
    if not model_dir.is_absolute():
        model_dir = default_manifest_path().parent.parent / model_dir
    if not model_dir.exists():
        raise ModelUnavailableError(f"Model directory does not exist for {name}: {model_dir}.")
    return model_dir


def verify_manifest(path: str | Path = "models/manifest.json") -> list[str]:
    manifest_path = default_manifest_path() if str(path) == "models/manifest.json" else Path(path)
    manifest = load_manifest(manifest_path)
    models = manifest.get("models", [])
    if not isinstance(models, list):
        raise ModelUnavailableError("Model manifest has invalid `models` shape.")

    verified: list[str] = []
    base_dir = manifest_path.parent.parent
    for model in models:
        if not isinstance(model, dict):
            raise ModelUnavailableError("Model manifest contains an invalid model entry.")
        name = str(model.get("name") or "")
        files = model.get("files")
        if not name or not isinstance(files, list):
            raise ModelUnavailableError("Model manifest entry is missing name or files.")
        for file_entry in files:
            if not isinstance(file_entry, dict):
                raise ModelUnavailableError(f"Invalid file entry for model {name}.")
            _verify_file_entry(base_dir, name, file_entry)
        verified.append(name)
    return verified


def _verify_file_entry(base_dir: Path, model_name: str, file_entry: dict[str, object]) -> None:
    rel_path = file_entry.get("path")
    expected_size = file_entry.get("size_bytes")
    expected_hash = file_entry.get("sha256")
    if not isinstance(rel_path, str) or not isinstance(expected_size, int) or not isinstance(
        expected_hash, str
    ):
        raise ModelUnavailableError(f"Invalid manifest file entry for model {model_name}.")
    file_path = base_dir / rel_path
    if not file_path.exists():
        raise ModelUnavailableError(f"Model file is missing: {file_path}.")
    actual_size = file_path.stat().st_size
    if actual_size != expected_size:
        raise ModelUnavailableError(
            f"Model file size mismatch for {file_path}: "
            f"expected {expected_size}, got {actual_size}."
        )
    actual_hash = _sha256(file_path)
    if actual_hash != expected_hash:
        raise ModelUnavailableError(f"Model file hash mismatch for {file_path}.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
