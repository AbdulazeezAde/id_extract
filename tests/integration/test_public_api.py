import numpy as np

from idextract import ExtractorConfig, IDExtractor
from idextract.schemas.result import ExtractionStatus


def test_public_api_returns_controlled_partial_without_ocr() -> None:
    image = np.full((400, 600, 3), 255, dtype=np.uint8)
    extractor = IDExtractor(ExtractorConfig(ocr_backend="none"))

    result = extractor.extract(image)

    assert result.status in {ExtractionStatus.PARTIAL, ExtractionStatus.REJECTED}
    assert result.document.has_mrz is False
    assert result.raw_ocr is None


def test_capabilities_import_path() -> None:
    capabilities = IDExtractor().capabilities()
    assert capabilities.cpu_only is True
    assert capabilities.active_ocr_backend == "paddle"
