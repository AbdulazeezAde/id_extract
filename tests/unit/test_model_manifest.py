import json
from pathlib import Path

import pytest

from idextract.exceptions import ModelUnavailableError
from idextract.runtime.model_manifest import resolve_model_dir, verify_manifest


def write_manifest(tmp_path: Path, *, content: bytes = b"model") -> Path:
    model_dir = tmp_path / "models" / "demo"
    model_dir.mkdir(parents=True)
    model_file = model_dir / "inference.json"
    model_file.write_bytes(content)
    manifest = tmp_path / "models" / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "name": "demo",
                        "path": str(model_dir),
                        "provider": "test",
                        "required": True,
                        "files": [
                            {
                                "path": "models/demo/inference.json",
                                "size_bytes": len(content),
                                "sha256": (
                                    "9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a"
                                    "0f70d652b6b825e4"
                                ),
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_verify_manifest_accepts_matching_files(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))

    assert verify_manifest(manifest) == ["demo"]
    assert resolve_model_dir("demo", {"models": manifest_data["models"]}).exists()


def test_verify_manifest_rejects_tampered_file(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    (tmp_path / "models" / "demo" / "inference.json").write_bytes(b"tampered")

    with pytest.raises(ModelUnavailableError, match="size mismatch|hash mismatch"):
        verify_manifest(manifest)


def test_verify_manifest_rejects_missing_file(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    (tmp_path / "models" / "demo" / "inference.json").unlink()

    with pytest.raises(ModelUnavailableError, match="missing"):
        verify_manifest(manifest)
