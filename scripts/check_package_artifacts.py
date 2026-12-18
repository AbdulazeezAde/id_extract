from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from idextract.runtime.model_manifest import load_manifest, verify_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()

    manifest = load_manifest()
    verified = verify_manifest()
    print(f"verified_models={','.join(verified)}")

    if args.wheel is not None:
        _verify_wheel(args.wheel, manifest)
        print(f"wheel_models_present={args.wheel}")


def _verify_wheel(wheel: Path, manifest: dict[str, object]) -> None:
    models = manifest.get("models", [])
    if not isinstance(models, list):
        raise SystemExit("manifest models must be a list")
    expected_paths = {
        file_entry["path"]
        for model in models
        if isinstance(model, dict)
        for file_entry in model.get("files", [])
        if isinstance(file_entry, dict) and isinstance(file_entry.get("path"), str)
    }
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    missing = sorted(path for path in expected_paths if path not in names)
    if missing:
        raise SystemExit(f"wheel is missing model files: {missing}")


if __name__ == "__main__":
    main()
