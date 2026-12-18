import json
from pathlib import Path


def test_benchmark_manifest_points_to_existing_images() -> None:
    benchmark_dir = Path("tests/fixtures/benchmark")
    manifest = json.loads((benchmark_dir / "manifest.json").read_text(encoding="utf-8"))

    fixtures = manifest["fixtures"]
    assert {fixture["name"] for fixture in fixtures} == {
        "clean_passport_mrz",
        "rotated_text",
        "low_contrast_text",
        "multilingual_labels",
    }
    for fixture in fixtures:
        assert (benchmark_dir / fixture["path"]).exists()
