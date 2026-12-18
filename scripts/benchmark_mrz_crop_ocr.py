from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from idextract import ExtractorConfig
from idextract.exceptions import IDExtractError
from idextract.extractor import IDExtractor
from idextract.inference.mrz_first import crop_mrz_region, run_mrz_first_ocr
from idextract.preprocessing.boundary import detect_and_rectify
from idextract.preprocessing.image_loader import load_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--crop-height-ratio", type=float, default=0.35)
    parser.add_argument("--crop-max-side", type=int, default=1600)
    parser.add_argument("--backend", choices=["paddle", "onnx"], action="append")
    args = parser.parse_args()

    backends = args.backend or ["paddle", "onnx"]
    payload = []
    for backend_name in backends:
        payload.append(
            _benchmark_backend(
                backend_name=backend_name,
                image_path=Path(args.image),
                runs=args.runs,
                warmup_runs=args.warmup_runs,
                crop_height_ratio=args.crop_height_ratio,
                crop_max_side=args.crop_max_side,
            )
        )
    print(json.dumps({"image": args.image, "results": payload}, indent=2))


def _benchmark_backend(
    *,
    backend_name: str,
    image_path: Path,
    runs: int,
    warmup_runs: int,
    crop_height_ratio: float,
    crop_max_side: int,
) -> dict[str, object]:
    config = ExtractorConfig(
        ocr_backend=backend_name,
        mrz_crop_height_ratio=crop_height_ratio,
        mrz_crop_max_side=crop_max_side,
    )
    extractor = IDExtractor(config)
    loaded = load_image(image_path, config)
    boundary = detect_and_rectify(loaded.image_rgb)
    crop, _ = crop_mrz_region(
        boundary.document_image,
        height_ratio=crop_height_ratio,
        max_side=crop_max_side,
    )
    for _ in range(warmup_runs):
        try:
            extractor.ocr_backend.detect_and_recognize(crop, language_hint=config.language_hint)
        except IDExtractError as exc:
            return _unavailable_result(
                backend_name=backend_name,
                runtime_name=extractor.ocr_backend.name,
                crop=crop,
                note=exc.message,
            )

    timings: list[float] = []
    recognized = False
    mrz_found = False
    for _ in range(runs):
        started = time.perf_counter()
        try:
            mrz, tokens, _ = run_mrz_first_ocr(
                boundary.document_image,
                backend=extractor.ocr_backend,
                height_ratio=crop_height_ratio,
                max_side=crop_max_side,
                language_hint=config.language_hint,
            )
        except IDExtractError as exc:
            return _unavailable_result(
                backend_name=backend_name,
                runtime_name=extractor.ocr_backend.name,
                crop=crop,
                note=exc.message,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        timings.append(elapsed_ms)
        recognized = recognized or bool(tokens)
        mrz_found = mrz_found or mrz is not None

    timings.sort()
    return {
        "backend": backend_name,
        "runtime_name": extractor.ocr_backend.name,
        "runs": len(timings),
        "crop_shape": list(crop.shape[:2]),
        "recognized_tokens": recognized,
        "mrz_found": mrz_found,
        "mean_ms": round(sum(timings) / len(timings), 2) if timings else 0.0,
        "p50_ms": round(statistics.median(timings), 2) if timings else 0.0,
        "p95_ms": round(_percentile(timings, 0.95), 2) if timings else 0.0,
        "note": (
            "ONNX OCR backend requires exported OCR ONNX artifacts."
            if backend_name == "onnx"
            else None
        ),
    }


def _unavailable_result(
    *,
    backend_name: str,
    runtime_name: str,
    crop: object,
    note: str,
) -> dict[str, object]:
    shape = list(crop.shape[:2]) if hasattr(crop, "shape") else []
    return {
        "backend": backend_name,
        "runtime_name": runtime_name,
        "runs": 0,
        "crop_shape": shape,
        "recognized_tokens": False,
        "mrz_found": False,
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "note": note,
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(round((len(values) - 1) * percentile))))
    return values[index]


if __name__ == "__main__":
    main()
