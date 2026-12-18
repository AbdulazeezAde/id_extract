from __future__ import annotations


class IDExtractError(Exception):
    error_code = "IDEXTRACT_ERROR"
    http_status = 500

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(IDExtractError):
    error_code = "CONFIGURATION_ERROR"


class ModelUnavailableError(IDExtractError):
    error_code = "MODEL_UNAVAILABLE"
    http_status = 503


class InputError(IDExtractError):
    error_code = "INVALID_INPUT"
    http_status = 400


class UnsupportedMediaTypeError(InputError):
    error_code = "UNSUPPORTED_MEDIA_TYPE"
    http_status = 415


class PayloadTooLargeError(InputError):
    error_code = "PAYLOAD_TOO_LARGE"
    http_status = 413


class ImageRejectedError(InputError):
    error_code = "IMAGE_REJECTED"
    http_status = 422


class ExtractionFailedError(IDExtractError):
    error_code = "EXTRACTION_FAILED"
