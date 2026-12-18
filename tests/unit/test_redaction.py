from idextract.telemetry.redaction import redact_payload


def test_redacts_sensitive_log_keys() -> None:
    payload = redact_payload(
        {"request_id": "ext_1", "document_number": "ABC123", "status": "partial"}
    )
    assert payload["request_id"] == "ext_1"
    assert payload["document_number"] == "[REDACTED]"
    assert payload["status"] == "partial"
