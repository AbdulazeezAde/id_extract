from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from idextract import IDExtractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    input_dir = Path(args.input)
    files = _fixture_files(input_dir)
    extractor = IDExtractor()
    for _ in range(args.warmup_runs):
        for path in files[:1]:
            extractor.extract(path)
    timings = []
    for _ in range(args.runs):
        for path in files:
            started = time.perf_counter()
            extractor.extract(path)
            timings.append((time.perf_counter() - started) * 1000)
    if timings:
        timings.sort()
        print(f"runs={len(timings)}")
        print(f"mean_ms={sum(timings) / len(timings):.2f}")
        print(f"p50_ms={statistics.median(timings):.2f}")
        print(f"p95_ms={_percentile(timings, 0.95):.2f}")
    else:
        print("runs=0")
        print("mean_ms=0.00")


def _fixture_files(input_dir: Path) -> list[Path]:
    manifest_path = input_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fixtures = manifest.get("fixtures", [])
        return [
            input_dir / fixture["path"]
            for fixture in fixtures
            if isinstance(fixture, dict) and isinstance(fixture.get("path"), str)
        ]
    return sorted(path for path in input_dir.iterdir() if path.is_file())


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(round((len(values) - 1) * percentile))))
    return values[index]


if __name__ == "__main__":
    main()
