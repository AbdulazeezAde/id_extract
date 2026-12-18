from __future__ import annotations

from idextract.runtime.model_manifest import load_manifest


class ModelRegistry:
    def __init__(self) -> None:
        self.manifest = load_manifest()
