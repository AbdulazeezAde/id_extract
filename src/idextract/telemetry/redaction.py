from __future__ import annotations

SENSITIVE_KEYS = {
    "name",
    "surname",
    "given_names",
    "full_name",
    "document_number",
    "date_of_birth",
    "address",
    "raw_ocr",
    "mrz",
    "barcode",
    "image",
    "path",
}


def redact_payload(payload: dict[str, object]) -> dict[str, object]:
    redacted: dict[str, object] = {}
    for key, value in payload.items():
        if any(sensitive in key.lower() for sensitive in SENSITIVE_KEYS):
            redacted[key] = "[REDACTED]"
        else:
            redacted[key] = value
    return redacted
