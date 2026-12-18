from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "models" / "manifest.json"
PADDLE_MODELS = {
    "PP-OCRv5_mobile_det": "PP-OCRv5_mobile_det_onnx",
    "en_PP-OCRv5_mobile_rec": "en_PP-OCRv5_mobile_rec_onnx",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "models" / "onnxocr"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    converter = shutil.which("paddle2onnx") or "paddle2onnx"
    if converter == "paddle2onnx" and not args.dry_run:
        raise SystemExit(
            "paddle2onnx is not installed for this Python environment. On Windows, PyPI "
            "currently does not provide a compatible paddle2onnx wheel for this environment. "
            "Run this script from Linux/macOS with paddle2onnx installed, then copy the "
            "exported models/onnxocr directory back into this repo."
        )

    output_root = Path(args.output_dir)
    exported: list[tuple[str, Path]] = []
    for paddle_name, onnx_name in PADDLE_MODELS.items():
        source_dir = ROOT / "models" / "paddleocr" / paddle_name
        output_dir = output_root / onnx_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "model.onnx"
        command = [
            converter,
            "--model_dir",
            str(source_dir),
            "--model_filename",
            "inference.json",
            "--params_filename",
            "inference.pdiparams",
            "--save_file",
            str(output_path),
            "--opset_version",
            str(args.opset),
        ]
        if args.dry_run:
            print(" ".join(command))
            continue
        subprocess.run(command, check=True)
        _copy_metadata(source_dir, output_dir)
        exported.append((onnx_name, output_dir))

    if not args.dry_run:
        _update_manifest(exported)
        print(f"exported={len(exported)}")


def _copy_metadata(source_dir: Path, output_dir: Path) -> None:
    for name in ["config.json", "inference.yml"]:
        source = source_dir / name
        if source.exists():
            shutil.copy2(source, output_dir / name)
    if source_dir.name == "en_PP-OCRv5_mobile_rec":
        config = json.loads((source_dir / "config.json").read_text(encoding="utf-8-sig"))
        postprocess = config.get("PostProcess", {})
        characters = postprocess.get("character_dict") if isinstance(postprocess, dict) else []
        (output_dir / "metadata.json").write_text(
            json.dumps({"character_dict": characters}, indent=2) + "\n",
            encoding="utf-8",
        )


def _update_manifest(exported: list[tuple[str, Path]]) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8-sig"))
    models = [
        model
        for model in manifest.get("models", [])
        if model.get("name") not in PADDLE_MODELS.values()
    ]
    for name, model_dir in exported:
        files = []
        for path in sorted(model_dir.iterdir()):
            if path.is_file():
                rel = path.relative_to(ROOT).as_posix()
                files.append(
                    {
                        "path": rel,
                        "size_bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
        models.append(
            {
                "name": name,
                "type": (
                    "onnx_ocr_detection"
                    if name.endswith("_det_onnx")
                    else "onnx_ocr_recognition"
                ),
                "path": model_dir.relative_to(ROOT).as_posix(),
                "provider": "onnxruntime",
                "required": False,
                "files": files,
            }
        )
    manifest["models"] = models
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
