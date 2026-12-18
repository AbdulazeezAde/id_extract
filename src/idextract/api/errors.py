from __future__ import annotations


def stable_error(error_code: str, message: str) -> dict[str, str]:
    return {"error_code": error_code, "message": message}
