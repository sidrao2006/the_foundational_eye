import numpy as np
import pytest

from preprocess.config import FailureRule
from preprocess.segment import IrisSegmenter, failure_reason

RULE = FailureRule(min_pupil_r=12, min_iris_r=16, ratio_min=0.1, ratio_max=0.8, max_centre_offset=0.5, min_visible_fraction=0.1)
MASK = np.ones((480, 640), dtype=np.uint8)
SPARSE_MASK = np.zeros((480, 640), dtype=np.uint8)
SPARSE_MASK[:10, :100] = 1        # 1,000 pixels against an iris ring of about 26,000


class FakeRecogniser:
    """Stands in for the Notre Dame networks: returns the circles it was given, on the 640 x 480 frame."""

    def __init__(self, pupil, iris, mask=MASK):
        self.result = (mask, np.array(pupil, dtype=float), np.array(iris, dtype=float))

    def fix_image(self, image):
        return image

    def segment_and_circApprox(self, image):
        return self.result


@pytest.mark.parametrize("pupil, iris, mask, reason", [
    ((320, 240, 40), (320, 240, 100), MASK, ""),
    ((320, 240, 40), (320, 240, 100), MASK * 0, "empty_mask"),
    ((320, 240, 10), (320, 240, 100), MASK, "pupil_too_small"),
    ((320, 240, 12), (320, 240, 15), MASK, "iris_too_small"),
    ((320, 240, 90), (320, 240, 100), MASK, "pupil_iris_ratio"),
    ((320, 340, 40), (320, 240, 100), MASK, "centres_too_far_apart"),
    ((320, 240, 40), (320, 240, 100), SPARSE_MASK, "visible_iris_fraction"),
])
def test_failure_rule(pupil, iris, mask, reason):
    assert failure_reason(mask, np.array(pupil, dtype=float), np.array(iris, dtype=float), RULE) == reason


def test_segmenter_returns_circles_in_original_pixels_or_the_failure():
    pixels = np.zeros((480, 800), dtype=np.uint8)
    good = IrisSegmenter(FakeRecogniser((320, 240, 40), (320, 240, 80)), RULE).segment(pixels)
    assert good.status == "ok" and good.iris == pytest.approx((400, 240, 100)) and good.pupil == pytest.approx((400, 240, 50))
    bad = IrisSegmenter(FakeRecogniser((320, 240, 40), (320, 240, 100), MASK * 0), RULE).segment(pixels)
    assert (bad.status, bad.reason, bad.iris) == ("empty_mask", "empty_mask", None)
