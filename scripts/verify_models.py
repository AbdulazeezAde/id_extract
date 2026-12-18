from __future__ import annotations

from idextract.runtime.model_manifest import load_manifest, verify_manifest
from idextract.runtime.onnx_session import verify_cpu_provider_available


def main() -> None:
    verify_cpu_provider_available()
    manifest = load_manifest()
    verified = verify_manifest()
    print(f"model_count={len(manifest.get('models', []))}")
    print(f"verified_models={','.join(verified)}")


if __name__ == "__main__":
    main()
