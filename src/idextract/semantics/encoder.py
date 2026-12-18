from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from idextract.runtime.model_manifest import resolve_model_dir
from idextract.runtime.onnx_session import create_cpu_session

SEMANTIC_MODEL_NAME = "semantic_hashing_encoder"
Vector = list[float]


class SemanticEncoder:
    name = "semantic_hashing_onnx"
    dimensions = 64

    def __init__(self, *, use_onnx: bool = True) -> None:
        self.use_onnx = use_onnx
        self._session: Any | None = None
        self._model_dir: Path | None = None

    def load(self) -> None:
        if not self.use_onnx or self._session is not None:
            return
        try:
            self._model_dir = resolve_model_dir(SEMANTIC_MODEL_NAME)
            metadata = json.loads(
                (self._model_dir / "metadata.json").read_text(encoding="utf-8")
            )
            self.dimensions = int(metadata.get("dimensions", self.dimensions))
            model_path = self._model_dir / "semantic_hashing_encoder.onnx"
            self._session = create_cpu_session(str(model_path))
        except Exception:
            self._session = None

    def encode(self, texts: list[str]) -> list[Vector]:
        raw_vectors = [_hashing_vector(text, self.dimensions) for text in texts]
        if not raw_vectors:
            return []
        if self._session is None:
            self.load()
        if self._session is not None:
            features = np.asarray(raw_vectors, dtype=np.float32)
            outputs = self._session.run(["embeddings"], {"features": features})[0]
            return [
                [float(value) for value in row]
                for row in np.asarray(outputs, dtype=np.float32).tolist()
            ]
        return [_normalize(vector) for vector in raw_vectors]


def cosine_similarity(left: Vector, right: Vector) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return max(0.0, min(1.0, sum(a * b for a, b in zip(left, right, strict=True))))


def _hashing_vector(text: str, dimensions: int) -> Vector:
    vector = [0.0] * dimensions
    normalized = f"  {' '.join(text.lower().split())}  "
    if len(normalized) < 3:
        normalized = normalized.ljust(3)
    for index in range(len(normalized) - 2):
        trigram = normalized[index : index + 3]
        digest = hashlib.sha256(trigram.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:2], "big") % dimensions
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[bucket] += sign
    return vector


def raw_feature_vector(text: str, dimensions: int = 64) -> Vector:
    return _hashing_vector(text, dimensions)


def _normalize(vector: Vector) -> Vector:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
