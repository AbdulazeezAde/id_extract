# Models

Model artifacts are controlled through `models/manifest.json`.

The current PaddleOCR CPU runtime expects:

- `models/paddleocr/PP-OCRv5_mobile_det`
- `models/paddleocr/en_PP-OCRv5_mobile_rec`

The current semantic runtime expects:

- `models/semantic/semantic_hashing_encoder/semantic_hashing_encoder.onnx`
- `models/semantic/semantic_hashing_encoder/metadata.json`

Run:

```bash
uv run --extra paddle python scripts/verify_models.py
```

Inference must load these local model artifacts and must not depend on implicit
runtime downloads. The semantic model currently normalizes deterministic text features
in ONNX Runtime CPU; replacing it with a multilingual sentence-transformer ONNX export
is the next semantic-model quality upgrade.
