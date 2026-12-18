from __future__ import annotations

from typing import Any

from idextract.exceptions import ConfigurationError

FORBIDDEN_PROVIDERS = {
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "ROCMExecutionProvider",
    "CoreMLExecutionProvider",
    "DirectMLExecutionProvider",
}


def verify_cpu_provider_available() -> bool:
    try:
        import onnxruntime as ort
    except Exception:
        return False
    available = set(ort.get_available_providers())
    if "CPUExecutionProvider" not in available:
        raise ConfigurationError("ONNX Runtime CPUExecutionProvider is unavailable.")
    return True


def create_cpu_session(model_path: str) -> Any:
    import onnxruntime as ort

    verify_cpu_provider_available()
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
