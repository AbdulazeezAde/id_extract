from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from idextract.config import ExtractorConfig
from idextract.exceptions import ImageRejectedError, PayloadTooLargeError, UnsupportedMediaTypeError
from idextract.schemas.input import ImageInput, LoadedImage

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "TIFF", "BMP"}


def _bytes_from_filelike(source: BinaryIO) -> bytes:
    position = source.tell() if source.seekable() else None
    data = source.read()
    if position is not None:
        source.seek(position)
    return data


def _open_pillow(source: ImageInput, config: ExtractorConfig) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = config.max_pixel_count
    max_bytes = config.max_file_size_mb * 1024 * 1024
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.stat().st_size > max_bytes:
                raise PayloadTooLargeError("Input image exceeds configured file-size limit.")
            return Image.open(path)
        if isinstance(source, (bytes, bytearray)):
            if len(source) > max_bytes:
                raise PayloadTooLargeError("Input image exceeds configured file-size limit.")
            return Image.open(io.BytesIO(source))
        if hasattr(source, "read"):
            data = _bytes_from_filelike(source)  # type: ignore[arg-type]
            if len(data) > max_bytes:
                raise PayloadTooLargeError("Input image exceeds configured file-size limit.")
            return Image.open(io.BytesIO(data))
    except UnidentifiedImageError as exc:
        raise UnsupportedMediaTypeError("Unsupported or corrupt image.") from exc
    except OSError as exc:
        raise ImageRejectedError("Unable to read image.") from exc
    raise UnsupportedMediaTypeError("Unsupported image input type.")


def load_image(source: ImageInput, config: ExtractorConfig) -> LoadedImage:
    if isinstance(source, np.ndarray):
        if source.ndim not in {2, 3}:
            raise ImageRejectedError("Image array must have two or three dimensions.")
        array = source
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        if array.shape[2] == 4:
            array = array[:, :, :3]
        image = Image.fromarray(array.astype("uint8")).convert("RGB")
        image_format = None
    elif isinstance(source, Image.Image):
        image = ImageOps.exif_transpose(source).convert("RGB")
        image_format = source.format
    else:
        raw = _open_pillow(source, config)
        image_format = raw.format
        if image_format not in SUPPORTED_FORMATS:
            raise UnsupportedMediaTypeError(
                f"Unsupported image format: {image_format or 'unknown'}."
            )
        if image_format == "TIFF":
            raw.seek(0)
        image = ImageOps.exif_transpose(raw).convert("RGB")

    width, height = image.size
    if min(width, height) < config.minimum_image_side:
        raise ImageRejectedError("Image dimensions are below the configured minimum.")
    if width * height > config.max_pixel_count:
        raise PayloadTooLargeError("Image exceeds configured pixel-count limit.")

    return LoadedImage(
        image_id=f"img_{uuid.uuid4().hex[:12]}",
        image_rgb=np.asarray(image),
        original_width=width,
        original_height=height,
        format=image_format,
    )
