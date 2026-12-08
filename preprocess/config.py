"""Settings of preprocess/config.yaml."""

from dataclasses import dataclass
from pathlib import Path

from common.config import RunSettings


@dataclass(frozen=True)
class SegmenterSettings:
    repo: Path                    # the Notre Dame OpenSourceIrisRecognition checkout
    code_dir: str                 # folder under repo holding modules/ and cfg.yaml
    weights_dir: Path             # git-ignored folder outside the submodule; missing weights are downloaded into it
    mask_weights: str             # file in weights_dir: the mask network
    circle_weights: str           # file in weights_dir: the circle-approximation network
    cuda: bool


@dataclass(frozen=True)
class FailureRule:
    min_pupil_r: float            # pixels, in the 640 x 480 frame the segmenter works in
    min_iris_r: float
    ratio_min: float              # pupil radius / iris radius
    ratio_max: float
    max_centre_offset: float      # distance between the circle centres, as a share of the iris radius
    min_visible_fraction: float   # mask pixels as a share of the area between the two circles


@dataclass(frozen=True)
class CropSettings:
    factor: float                 # side = factor x 2 x iris radius
    pad_value: int
    out_size: int


@dataclass(frozen=True)
class PreprocessConfig(RunSettings):
    segmenter: SegmenterSettings
    failure_rule: FailureRule
    crop: CropSettings
    ablation_crop_factors: tuple[float, ...]
    checkpoint_every: int
    sample_per_cell: int | None   # process only this many images per dataset x sensor x class (a small real-data run)
