import numpy as np
import pytest

from preprocess.segment import back_map


@pytest.mark.parametrize("size, original, primed", [
    # Notre Dame fix_image then maps the (padded) image to 640 x 480; hand-worked for each aspect-ratio case
    ((640, 480), (320, 240, 100), (320, 240, 100)),    # 4:3, no change
    ((800, 480), (400, 240, 100), (320, 240, 80)),     # wide: padded to 800 x 600 (60 rows top), scaled by 0.8
    ((400, 480), (200, 240, 100), (320, 240, 100)),    # narrow: padded to 640 x 480 (120 columns left)
    ((300, 300), (150, 150, 60), (320, 240, 96)),      # square: padded to 400 x 300 (50 columns left), scaled by 1.6
])
def test_circle_back_mapping_inverts_fix_image(size, original, primed):
    assert back_map(np.array(primed, dtype=float), *size) == pytest.approx(original)
