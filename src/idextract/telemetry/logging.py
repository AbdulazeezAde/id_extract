from __future__ import annotations

import logging

from idextract.telemetry.redaction import redact_payload

logger = logging.getLogger("idextract")


def log_event(event: str, payload: dict[str, object]) -> None:
    logger.info("%s %s", event, redact_payload(payload))
