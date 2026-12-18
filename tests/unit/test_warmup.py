from idextract import ExtractorConfig, IDExtractor


def test_warmup_loads_ocr_backend_once() -> None:
    extractor = IDExtractor(ExtractorConfig(ocr_backend="none"))

    extractor.warmup()
    extractor.warmup()

    assert extractor.capabilities().active_ocr_backend == "none"
