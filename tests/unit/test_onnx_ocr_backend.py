from pathlib import Path
from types import SimpleNamespace

import numpy as np

from idextract import ExtractorConfig
from idextract.ocr import onnx_backend
from idextract.ocr.onnx_backend import ONNXOCRBackend


class FakeSession:
    def __init__(self, output: np.ndarray) -> None:
        self.output = output

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="x")]

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        return [self.output]


def test_onnx_backend_detects_and_recognizes_with_cpu_sessions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    det_dir = tmp_path / "det"
    rec_dir = tmp_path / "rec"
    det_dir.mkdir()
    rec_dir.mkdir()
    (det_dir / "model.onnx").write_bytes(b"det")
    (rec_dir / "model.onnx").write_bytes(b"rec")
    (rec_dir / "metadata.json").write_text(
        '{"character_dict": ["A", "B", "<"]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(onnx_backend, "verify_manifest", lambda: ["ok"])
    monkeypatch.setattr(
        onnx_backend,
        "_resolve_onnx_dir",
        lambda name: det_dir if name == onnx_backend.DET_MODEL_NAME else rec_dir,
    )

    det_output = np.zeros((1, 1, 64, 64), dtype=np.float32)
    det_output[:, :, 18:36, 8:52] = 0.95
    rec_output = np.zeros((1, 4, 4), dtype=np.float32)
    rec_output[0, :, 0] = 0.1
    rec_output[0, 0, 1] = 0.9
    rec_output[0, 1, 1] = 0.8
    rec_output[0, 2, 2] = 0.85
    rec_output[0, 3, 0] = 0.95

    def session_factory(path: str) -> FakeSession:
        return FakeSession(det_output if Path(path).parent.name == "det" else rec_output)

    backend = ONNXOCRBackend(
        ExtractorConfig(ocr_backend="onnx", max_image_side=128),
        session_factory=session_factory,
    )

    tokens = backend.detect_and_recognize(np.full((128, 128, 3), 255, dtype=np.uint8))

    assert len(tokens) == 1
    assert tokens[0].text == "AB"
    assert tokens[0].source_variant == "onnx"
    assert 0.0 <= tokens[0].bounding_box.x1 <= tokens[0].bounding_box.x2 <= 1.0


def test_ctc_decode_removes_blanks_and_repeated_indices() -> None:
    logits = np.zeros((1, 5, 3), dtype=np.float32)
    logits[0, 0, 1] = 0.9
    logits[0, 1, 1] = 0.8
    logits[0, 2, 0] = 0.7
    logits[0, 3, 2] = 0.85
    logits[0, 4, 0] = 0.95

    text, confidence = onnx_backend._decode_ctc(logits, ["A", "B"])

    assert text == "AB"
    assert confidence > 0.8
