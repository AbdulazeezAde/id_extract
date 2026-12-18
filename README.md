# idextract

CPU-only identity document information extraction package.

This library extracts structured fields from ID-like documents. It does not verify
document authenticity and must not be used as proof that a document is genuine.

```python
from idextract import ExtractorConfig, IDExtractor

extractor = IDExtractor(ExtractorConfig(return_raw_ocr=False))
result = extractor.extract("id_card.jpg")
print(result.model_dump_json(indent=2))
```

Current implementation status is tracked in `PROGRESS.md`.
