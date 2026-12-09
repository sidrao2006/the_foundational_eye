"""Decode an image file to 8-bit single-channel greyscale and measure it."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from dataprep.explore import estimate_jpeg_quality

DEEP_MODES = {"I;16", "I;16L", "I;16B", "I", "F"}
COLOUR_MODES = {"RGB", "RGBA"}


@dataclass(frozen=True)
class Decoded:
    status: str                   # ok, visible_light or unreadable
    pixels: np.ndarray | None     # uint8 [height, width]; None unless status is ok
    flags: tuple[str, ...] = ()
    stats: dict[str, float | None] | None = None


def decode_image(path: Path) -> Decoded:
    """Greyscale pixels and image statistics; colour images whose channels differ are not NIR and are not decoded."""
    try:
        with Image.open(path) as image:
            quality = estimate_jpeg_quality(image.quantization[0]) if image.format == "JPEG" else None   # the transposed copy has no format or tables
            return _to_grey(ImageOps.exif_transpose(image), quality)
    except Exception:  # whatever the reason, the file cannot be used
        return Decoded("unreadable", None)


def _to_grey(image: Image.Image, jpeg_quality: int | None) -> Decoded:
    flags: tuple[str, ...] = ()
    if image.mode == "L":
        pixels = np.asarray(image)
    elif image.mode in DEEP_MODES:
        pixels = _rescale_to_8_bit(np.asarray(image).astype(np.float64))
        if pixels is None:
            return Decoded("unreadable", None)
    elif image.mode in COLOUR_MODES:
        colour = np.asarray(image.convert("RGB"))
        if not (np.array_equal(colour[..., 0], colour[..., 1]) and np.array_equal(colour[..., 0], colour[..., 2])):
            return Decoded("visible_light", None)
        pixels = colour[..., 0]
    else:
        pixels = np.asarray(image.convert("L"))
        flags = (f"mode_converted_{image.mode}",)
    return Decoded("ok", pixels, flags, image_statistics(pixels, jpeg_quality))


def _rescale_to_8_bit(values: np.ndarray) -> np.ndarray | None:
    """Map the image's own minimum..maximum to 0..255; a constant image has no range to map."""
    low, high = values.min(), values.max()
    if high == low:
        return None
    return np.rint((values - low) * (255 / (high - low))).astype(np.uint8)


def image_statistics(pixels: np.ndarray, jpeg_quality: int | None) -> dict[str, float | None]:
    """Mean and spread of intensity, sharpness (variance of the Laplacian) and JPEG quality: inputs of the metadata probe."""
    return {
        "intensity_mean": float(pixels.mean()),
        "intensity_std": float(pixels.std()),
        "sharpness": float(cv2.Laplacian(pixels, cv2.CV_64F).var()),
        "jpeg_quality": jpeg_quality,
    }
