"""Wrap the Notre Dame iris segmenter (not edited) and map its circles back to original image pixels."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from preprocess.config import FailureRule, SegmenterSettings
from preprocess.crop import Circle
from preprocess.weights import ensure_weights

SEGMENTER_FRAME = (640, 480)      # width, height of the image the Notre Dame networks are run on
ISO_ASPECT = (1.333, 1.334)       # aspect ratios the Notre Dame code resizes without padding


@dataclass(frozen=True)
class Segmentation:
    status: str                   # ok, failed_quality or empty_mask
    reason: str                   # which rule failed; empty when ok
    pupil: Circle | None          # circles in original image pixels
    iris: Circle | None


def load_recogniser(settings: SegmenterSettings) -> Any:
    """Build the Notre Dame irisRecognition once: weights fetched and verified first, every path in its cfg.yaml made absolute."""
    ensure_weights(settings.weights_dir, (settings.mask_weights, settings.circle_weights))
    code_dir = settings.repo / settings.code_dir
    sys.path.insert(0, str(code_dir))
    from modules.irisRecognition import irisRecognition  # the Notre Dame code, imported where it is installed

    class SegmentationOnly(irisRecognition):
        def load_filters(self, *_):
            return []             # the matching filters are never used, so their file is not needed

    cfg = yaml.safe_load((code_dir / "cfg.yaml").read_text())
    weights_dir = settings.weights_dir.resolve()
    cfg["mask_model_path"] = str(weights_dir / settings.mask_weights)
    cfg["circle_model_path"] = str(weights_dir / settings.circle_weights)
    cfg["cuda"] = settings.cuda
    return SegmentationOnly(cfg)


class IrisSegmenter:
    """Pupil and iris circles of one greyscale image, with the study's failure rule applied."""

    def __init__(self, recogniser: Any, rule: FailureRule):
        self.recogniser = recogniser
        self.rule = rule

    def segment(self, pixels: np.ndarray) -> Segmentation:
        height, width = pixels.shape
        fixed = self.recogniser.fix_image(Image.fromarray(pixels))
        mask, pupil, iris = self.recogniser.segment_and_circApprox(fixed)
        reason = failure_reason(mask, pupil, iris, self.rule)
        if reason:
            return Segmentation("empty_mask" if reason == "empty_mask" else "failed_quality", reason, None, None)
        return Segmentation("ok", "", back_map(pupil, width, height), back_map(iris, width, height))


def failure_reason(mask: np.ndarray, pupil: np.ndarray, iris: np.ndarray, rule: FailureRule) -> str:
    """The first rule the circles break, in the 640 x 480 frame; empty when none."""
    if not mask.any():
        return "empty_mask"
    pupil_r, iris_r = pupil[2], iris[2]
    if pupil_r < rule.min_pupil_r:
        return "pupil_too_small"
    if iris_r < rule.min_iris_r:
        return "iris_too_small"
    if not rule.ratio_min <= pupil_r / iris_r <= rule.ratio_max:
        return "pupil_iris_ratio"
    if math.dist(pupil[:2], iris[:2]) > rule.max_centre_offset * iris_r:
        return "centres_too_far_apart"
    if np.count_nonzero(mask) / (math.pi * (iris_r**2 - pupil_r**2)) < rule.min_visible_fraction:
        return "visible_iris_fraction"
    return ""


def back_map(circle: np.ndarray, width: int, height: int) -> Circle:
    """Undo the padding and resizing of the Notre Dame fix_image, using its exact geometry (int() truncation included).

    The radius uses the horizontal factor; the vertical one differs by under 0.2%.
    """
    x, y, radius = (float(value) for value in circle)
    frame_width, frame_height = SEGMENTER_FRAME
    aspect = width / height
    if ISO_ASPECT[0] <= aspect <= ISO_ASPECT[1]:
        return x * width / frame_width, y * height / frame_height, radius * width / frame_width
    if aspect < ISO_ASPECT[0]:
        padded_width = int(height * 4 / 3)
        pad_x = int((height * 4 / 3 - width) / 2)
        return x * padded_width / frame_width - pad_x, y * height / frame_height, radius * padded_width / frame_width
    padded_height = int(width * 3 / 4)
    pad_y = int((width * 3 / 4 - height) / 2)
    return x * width / frame_width, y * padded_height / frame_height - pad_y, radius * width / frame_width
