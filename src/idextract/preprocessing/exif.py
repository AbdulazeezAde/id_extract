from PIL import Image, ImageOps


def apply_exif_orientation(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image)
