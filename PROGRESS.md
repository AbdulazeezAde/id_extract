# idextract Progress

Source of truth: `implementation.md.txt`.

## Completed

- Created the requested Python package structure.
- Added Phase 0 foundation: config, public API, schemas, exceptions, capabilities, CLI,
  redacted logging helpers, ONNX CPU provider guard, and tests.
- Added Phase 1 starter implementation: image loader, EXIF correction, input validation,
  quality assessment, whole-image fallback boundary handling, and transformation metadata.
- Added Phase 2 OCR runtime: OCR backend protocol, deterministic no-op backend,
  Paddle/ONNX adapter boundaries, PaddleOCR CPU model loading, Paddle output adaptation,
  token normalization, line reconstruction, and reading order.
- Added Phase 3 starter implementation: MRZ checksum/parser support for TD1, TD2, TD3,
  candidate detection, safe optional barcode adapter, and generic barcode payload parsing.
- Added Phase 4/5 starter implementation: universal ontology, rule-based label/value
  extraction, source reconciliation, validation, confidence scoring, and review policy.
- Added optional FastAPI endpoints and non-PII error handling.
- Generated `uv.lock`.
- Added required documentation files under `docs/`.
- Copied verified PaddleOCR CPU models into `models/paddleocr/`.
- Added model manifest hashes and runtime model integrity verification.
- Updated PaddleOCR backend to load the local project model directories instead of
  relying on Paddle's user cache.
- Fixed MRZ detection for OCR outputs where Paddle drops trailing filler characters.
- Fixed MRZ date-century handling so issue and expiry dates resolve to 20xx instead of
  19xx, while birth dates keep historical century logic.
- Verified `passport-data.jpg` returns a completed, MRZ-backed extraction without printing
  raw identity values.
- Added approved non-sensitive image fixtures for clean passport MRZ, rotated text,
  low-contrast text, and multilingual labels.
- Added golden MRZ fixture metadata and regression tests.
- Added benchmark fixture manifest and benchmark script p50/p95 reporting.
- Added cached ontology-vector semantic matching with deterministic local embeddings.
- Added packaging checks for wheel/Docker model inclusion and model verification.
- Added semantic ONNX export path and artifact under `models/semantic/semantic_hashing_encoder`.
- Registered and hash-verified the semantic ONNX model in `models/manifest.json`.
- Updated runtime semantic encoder to use ONNX Runtime CPU when the artifact is present.
- Added service warmup so FastAPI startup loads OCR and semantic models before readiness.
- Added MRZ-first OCR for passport-style documents using a resized lower-document crop.
- Added skip-full-page OCR behavior when MRZ crop parsing succeeds.
- Added MRZ crop OCR benchmark script comparing Paddle and ONNX backends on the same crop.
- Hardened MRZ candidate cleanup for crop OCR artifacts: `PP` doc-type confusion,
  angle-symbol filler confusion, and trailing punctuation noise.
- Replaced the ONNX OCR no-op placeholder with a manifest-backed ONNX Runtime CPU backend
  that implements DB detector preprocessing/postprocessing, perspective text crops, and
  CTC recognizer decoding when exported OCR ONNX artifacts are present.
- Added `scripts/export_paddle_ocr.py` to export local PaddleOCR artifacts to ONNX and
  register them in `models/manifest.json`; dry-run prints the exact conversion commands.
- Added ONNX OCR backend tests with fake CPU sessions so the runtime contract is covered
  without requiring large exported artifacts in this checkout.
- Added requested Codex memory checkpoint:
  `C:\Users\abdul\.codex\memories\extensions\ad_hoc\notes\2026-07-13-idextract-foundation.md`.

## Next

- Expand golden tests from MRZ parser-level checks to full image-to-JSON extraction
  once synthetic OCR reliability is acceptable.
- Add Docker build validation in CI or a local packaging job.

## Deferred

- Upgrade the semantic ONNX artifact to a multilingual sentence-transformer export
  when a controlled source model download/export environment is available.
- Export real OCR ONNX artifacts on Linux/macOS with `paddle2onnx`, then copy back
  `models/onnxocr/` and benchmark ONNX OCR locally. This is skipped for the current
  Windows finalization pass.

## Verified

- `uv lock`
- `uv run pytest -q`
- `uv run --extra dev ruff check .`
- `uv run --extra dev --extra api mypy src`
- `uv run python scripts/verify_models.py`
- `uv run idextract capabilities`
- `uv run --extra paddle --extra dev pytest tests/integration/test_paddle_ocr_runtime.py -q`
- `uv run --extra paddle --extra dev pytest -q`
- `uv run --extra paddle --extra dev ruff check src tests`
- `uv run --extra paddle --extra dev --extra api mypy src`
- `uv run --extra paddle idextract capabilities`
- `uv run --extra paddle python scripts/verify_models.py`
- Redacted `passport-data.jpg` extraction check: completed, passport, MRZ present,
  MRZ-backed fields extracted.
- Redacted `passport-data.jpg` date check: `date_of_expiry=2033-01-14`.
- `uv build --wheel`
- `uv run --extra paddle python scripts/check_package_artifacts.py --wheel dist\idextract-0.1.0-py3-none-any.whl`
- `uv run --extra paddle python scripts/benchmark_pipeline.py --input tests/fixtures/benchmark --warmup-runs 0 --runs 1`
- `uv run --extra dev python scripts/export_semantic_encoder.py`
- `uv run --extra paddle --extra dev pytest tests/unit/test_semantic_embeddings.py -q`
- `uv run --extra paddle --extra dev pytest tests/unit/test_warmup.py tests/integration/test_public_api.py -q`
- `uv run --extra paddle --extra dev pytest -q` => 31 passed.
- `uv run --extra dev ruff check .`
- `uv run --extra dev --extra api mypy src`
- `uv run --extra paddle python scripts/benchmark_mrz_crop_ocr.py --image passport-data.jpg --runs 1 --warmup-runs 1 --crop-max-side 1000 --crop-height-ratio 0.45`
- Warmed optimized `passport-data.jpg` extraction: completed passport, MRZ present,
  no full `ocr` stage, `mrz_crop_ocr` about 27.1s.
- `uv run --extra dev pytest tests\unit\test_onnx_ocr_backend.py -q`
- `uv run python scripts\export_paddle_ocr.py --dry-run`
- `uv run --extra paddle python scripts\benchmark_mrz_crop_ocr.py --image passport-data.jpg --runs 1 --warmup-runs 0 --backend onnx`
- `uv run --extra paddle python scripts\verify_models.py` => `model_count=3`.
- Finalization pass:
  - `uv run --extra paddle --extra dev pytest -q` => 33 passed.
  - `uv run --extra dev ruff check .`
  - `uv run --extra dev --extra api mypy src`
  - `uv run --extra paddle python scripts\verify_models.py`
  - `uv build --wheel`
  - `uv run --extra paddle python scripts\check_package_artifacts.py --wheel dist\idextract-0.1.0-py3-none-any.whl`
- Final optimized `passport-data.jpg` extraction: completed passport, MRZ present,
  stages were `input`, `preprocessing`, `mrz_crop_ocr`, `semantic_extraction`,
  `reconciliation`; no full-page `ocr` stage; total about 20.5s in this run.

## Runtime Notes

- Default OCR backend is now `paddle`.
- PaddleOCR CPU loads `PP-OCRv5_mobile_det` and `en_PP-OCRv5_mobile_rec`.
- MKL-DNN is disabled in the backend because PaddlePaddle 3.3.1 failed on this Windows
  environment with a oneDNN `ConvertPirAttribute2RuntimeAttribute` runtime error.
- Paddle model loading was verified locally. Models were cached under
  `C:\Users\abdul\.paddlex\official_models\`.
- Paddle model files are now also stored under `models/paddleocr/` and verified through
  `models/manifest.json`.
- The ONNX OCR backend now has real ONNX Runtime CPU inference code, but requires exported
  OCR ONNX artifacts named `PP-OCRv5_mobile_det_onnx` and
  `en_PP-OCRv5_mobile_rec_onnx`.
- MRZ-first skips full-page OCR after successful MRZ parsing, but Paddle crop OCR is still
  around 27-29s warmed on `passport-data.jpg` in this Windows CPU environment.
- `paddle2onnx` cannot be installed from PyPI on this Windows `win_amd64` environment;
  the exporter must be run from a supported Linux/macOS environment, then the exported
  `models/onnxocr/` directory can be copied back and verified locally.
