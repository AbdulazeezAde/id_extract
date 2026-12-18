# Security

Identity document data is treated as sensitive.

- Input images are processed in memory by default.
- Raw OCR is omitted unless explicitly requested.
- Debug image persistence is disabled in production mode.
- Logs must use redaction helpers and avoid PII values.
- Barcode URLs are never fetched.
