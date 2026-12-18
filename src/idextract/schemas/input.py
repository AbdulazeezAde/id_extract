from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, TypeAlias

import numpy as np
from PIL import Image
from pydantic import BaseModel

ImageInput: TypeAlias = str | Path | bytes | bytearray | BinaryIO | Image.Image | np.ndarray


class LoadedImage(BaseModel):
    image_id: str
    image_rgb: np.ndarray
    original_width: int
    original_height: int
    format: str | None = None

    model_config = {"arbitrary_types_allowed": True}
