"""Square crop around the iris, resized to the model input size in a single resampling step."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

Circle = tuple[float, float, float]   # x, y, radius in pixels


@dataclass(frozen=True)
class Crop:
    pixels: np.ndarray            # uint8 [out_size, out_size]
    side: float                   # side of the crop box in original pixels
    scale: float                  # out_size / side
    pad_fraction: float           # share of the crop box that lies outside the original image


def crop_iris(pixels: np.ndarray, iris: Circle, factor: float, pad_value: int, out_size: int) -> Crop:
    """The factor x 2r square around the iris centre; grey fills what falls outside the image."""
    x, y, radius = iris
    side = factor * 2 * radius
    left, top = x - side / 2, y - side / 2
    height, width = pixels.shape
    pad_fraction = max(0.0, 1 - _overlap(left, top, side, width, height) / side**2)
    padded, box = _pad_to_contain(pixels, (left, top, left + side, top + side), pad_value)
    resized = padded.resize((out_size, out_size), Image.Resampling.BICUBIC, box=box)
    return Crop(np.asarray(resized), side, out_size / side, pad_fraction)


def _overlap(left: float, top: float, side: float, width: int, height: int) -> float:
    """Area of the box that lies inside the image."""
    inside_x = max(0.0, min(left + side, width) - max(left, 0.0))
    inside_y = max(0.0, min(top + side, height) - max(top, 0.0))
    return inside_x * inside_y


def _pad_to_contain(pixels: np.ndarray, box: tuple[float, float, float, float], pad_value: int):
    """Pad the image by whole pixels (no resampling) so the box fits inside it; return the image and the shifted box."""
    left, top, right, bottom = box
    height, width = pixels.shape
    pad_left, pad_top = max(0, int(np.ceil(-left))), max(0, int(np.ceil(-top)))
    pad_right, pad_bottom = max(0, int(np.ceil(right - width))), max(0, int(np.ceil(bottom - height)))
    canvas = np.full((height + pad_top + pad_bottom, width + pad_left + pad_right), pad_value, dtype=np.uint8)
    canvas[pad_top:pad_top + height, pad_left:pad_left + width] = pixels
    return Image.fromarray(canvas), (left + pad_left, top + pad_top, right + pad_left, bottom + pad_top)
