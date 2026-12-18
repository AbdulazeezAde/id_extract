from __future__ import annotations

from idextract.config import ExtractorConfig
from idextract.runtime.onnx_session import verify_cpu_provider_available
from idextract.schemas.result import CapabilityReport
from idextract.version import __version__


def get_capabilities(config: ExtractorConfig) -> CapabilityReport:
    semantic = ["rules"]
    try:
        has_onnx_cpu = verify_cpu_provider_available()
    except Exception:
        has_onnx_cpu = False
    if has_onnx_cpu:
        semantic.append("onnx_cpu")
    return CapabilityReport(
        package_version=__version__,
        ocr_backends=["none", "paddleocr_cpu", "onnx"],
        active_ocr_backend=config.ocr_backend,
        semantic_backends=semantic,
        barcode_enabled=config.enable_barcodes,
    )
