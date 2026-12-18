from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from idextract.semantics.encoder import SemanticEncoder, raw_feature_vector

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "semantic_hashing_encoder"
MODEL_DIR = ROOT / "models" / "semantic" / MODEL_NAME
ONNX_PATH = MODEL_DIR / "semantic_hashing_encoder.onnx"
METADATA_PATH = MODEL_DIR / "metadata.json"
MANIFEST_PATH = ROOT / "models" / "manifest.json"
DIMENSIONS = 64
PARITY_THRESHOLD = 0.999


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--int8", action="store_true", help="Reserved for future quantized export.")
    args = parser.parse_args()
    if args.int8:
        raise SystemExit("INT8 semantic export is not implemented yet.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _write_onnx_model()
    _write_metadata()
    _verify_parity()
    _update_manifest()
    print(f"exported={ONNX_PATH}")


def _write_onnx_model() -> None:
    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, DIMENSIONS])
    embeddings = helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, [None, DIMENSIONS])
    epsilon = helper.make_tensor(
        "epsilon",
        TensorProto.FLOAT,
        dims=[1],
        vals=[1e-12],
    )
    nodes = [
        helper.make_node("Mul", ["features", "features"], ["squared"]),
        helper.make_node("ReduceSum", ["squared"], ["sum_squared"], axes=[1], keepdims=1),
        helper.make_node("Sqrt", ["sum_squared"], ["norm"]),
        helper.make_node("Add", ["norm", "epsilon"], ["safe_norm"]),
        helper.make_node("Div", ["features", "safe_norm"], ["embeddings"]),
    ]
    graph = helper.make_graph(nodes, MODEL_NAME, [features], [embeddings], initializer=[epsilon])
    model = helper.make_model(
        graph,
        producer_name="idextract",
        opset_imports=[helper.make_operatorsetid("", 12)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, ONNX_PATH)


def _write_metadata() -> None:
    METADATA_PATH.write_text(
        json.dumps(
            {
                "name": MODEL_NAME,
                "type": "semantic_encoder",
                "feature_extractor": "sha256_trigram_hashing",
                "dimensions": DIMENSIONS,
                "pooling": "none",
                "normalization": "l2",
                "onnx_input": "features",
                "onnx_output": "embeddings",
                "parity_threshold": PARITY_THRESHOLD,
                "source_model": "idextract deterministic semantic hashing encoder",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _verify_parity() -> None:
    texts = ["date of birth", "document number", "nationality", "surname"]
    local = np.asarray(SemanticEncoder(use_onnx=False).encode(texts), dtype=np.float32)
    raw = np.asarray([raw_feature_vector(text, DIMENSIONS) for text in texts], dtype=np.float32)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    exported = session.run(["embeddings"], {"features": raw})[0]
    similarities = np.sum(local * exported, axis=1)
    minimum = float(np.min(similarities))
    if minimum < PARITY_THRESHOLD:
        raise SystemExit(f"ONNX parity below threshold: {minimum:.6f}")


def _update_manifest() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8-sig"))
    models = [model for model in manifest.get("models", []) if model.get("name") != MODEL_NAME]
    models.append(
        {
            "name": MODEL_NAME,
            "type": "semantic_encoder",
            "path": "models/semantic/semantic_hashing_encoder",
            "provider": "onnxruntime",
            "required": True,
            "metadata": {
                "dimensions": DIMENSIONS,
                "normalization": "l2",
                "feature_extractor": "sha256_trigram_hashing",
                "parity_threshold": PARITY_THRESHOLD,
            },
            "files": [_file_entry(ONNX_PATH), _file_entry(METADATA_PATH)],
        }
    )
    manifest["models"] = models
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _file_entry(path: Path) -> dict[str, object]:
    rel = path.relative_to(ROOT).as_posix()
    return {
        "path": rel,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
