import numpy as np
import pytest

from preprocess.crop import crop_iris


def test_crop_inside_the_image_is_one_resize_with_no_padding():
    crop = crop_iris(np.full((100, 100), 200, dtype=np.uint8), (50, 50, 20), factor=1.25, pad_value=127, out_size=224)
    assert crop.pixels.shape == (224, 224) and crop.side == 50 and crop.scale == pytest.approx(224 / 50)
    assert crop.pad_fraction == 0 and set(np.unique(crop.pixels)) == {200}


def test_crop_past_the_corner_is_padded_with_grey_and_reports_the_padded_share():
    crop = crop_iris(np.full((100, 100), 200, dtype=np.uint8), (10, 10, 20), factor=1.25, pad_value=127, out_size=224)
    assert crop.pad_fraction == pytest.approx(1 - 35 * 35 / 50**2)     # box (-15..35) overlaps the image by 35 x 35
    assert crop.pixels[0, 0] == 127 and crop.pixels[-1, -1] == 200
