# Supported Scripts

The current runtime uses PaddleOCR CPU as the default OCR backend with local model
artifacts registered in `models/manifest.json`.

The ONNX OCR backend has runtime code and tests, but is deferred until exported OCR
ONNX artifacts are available. `scripts/export_paddle_ocr.py --dry-run` prints the
conversion commands. The actual conversion requires `paddle2onnx`, which is not
available for this Windows `win_amd64` environment from PyPI.

OCR language packs are runtime resources, not country or document templates.
