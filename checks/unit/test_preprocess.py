import dataclasses
import logging

import numpy as np
from PIL import Image

from checks.unit.test_segment import MASK, RULE, FakeRecogniser
from checks.unit.toy_data import make_toy_config
from common.io import read_parquet
from common.tables import included_images
from dataprep.explore import run_explore
from dataprep.manifest import build_manifest
from preprocess.config import CropSettings, PreprocessConfig, SegmenterSettings
from preprocess.process import run_ablation_crops, run_crops
from preprocess.segment import IrisSegmenter

LOGGER = logging.getLogger("test")


class FailsWhenTopLeftPixelIsZero(FakeRecogniser):
    """Records how many images it saw; an image whose top-left pixel is 0 gets an empty mask."""

    def __init__(self):
        super().__init__((320, 240, 40), (320, 240, 80))
        self.seen = 0

    def segment_and_circApprox(self, image):
        self.seen += 1
        mask = MASK * 0 if np.asarray(image)[0, 0] == 0 else MASK
        return mask, *self.result[1:]


def prepare(tmp_path, sample_per_cell=None):
    data_config, paths = make_toy_config(tmp_path)
    run_explore(data_config, paths, LOGGER)
    build_manifest(data_config, paths, LOGGER)
    config = PreprocessConfig(
        run_name="t", runs_root=data_config.runs_root, seed=0, steps=("crops",),
        segmenter=SegmenterSettings(repo=tmp_path, code_dir=".", weights_dir=tmp_path, mask_weights="", circle_weights="", cuda=False), failure_rule=RULE,
        crop=CropSettings(factor=1.25, pad_value=127, out_size=224), ablation_crop_factors=(1.5,),
        checkpoint_every=2, sample_per_cell=sample_per_cell)
    return config, paths


def test_crops_are_written_failures_recorded_and_a_rerun_does_nothing(tmp_path):
    config, paths = prepare(tmp_path)
    recogniser = FailsWhenTopLeftPixelIsZero()
    run_crops(config, paths, LOGGER, IrisSegmenter(recogniser, RULE))
    manifest = read_parquet(paths.manifest)
    assert manifest.decode_status.eq("ok").all() and manifest.seg_status.value_counts().to_dict() == {"ok": 7, "empty_mask": 1}
    ok = included_images(manifest)
    assert len(ok) == 7 and all(Image.open(path).size == (224, 224) for path in ok.png_path)
    assert manifest.loc[manifest.seg_status == "empty_mask", "png_path"].isna().all()
    seen = recogniser.seen
    run_crops(config, paths, LOGGER, IrisSegmenter(recogniser, RULE))
    assert recogniser.seen == seen                                    # finished images and recorded failures are not redone
    run_ablation_crops(config, paths, LOGGER)
    assert len(list(paths.crops(1.5).rglob("*.png"))) == 7


def test_sample_per_cell_limits_the_run(tmp_path):
    config, paths = prepare(tmp_path, sample_per_cell=1)
    run_crops(config, paths, LOGGER, IrisSegmenter(FailsWhenTopLeftPixelIsZero(), RULE))
    assert read_parquet(paths.manifest).decode_status.notna().sum() == 5      # dataset x sensor x class cells


def test_qc_contact_sheets_are_written_per_cell_with_failures_marked(tmp_path):
    import cv2
    import numpy as np
    import pandas as pd
    from checks.config import ChecksConfig, HookSettings, QcSettings, ResourceSettings, SmokeSettings
    from checks.qc import check_qc
    from common.io import write_parquet
    from common.paths import RunPaths
    paths = RunPaths.of(tmp_path, "t")
    rows = []
    for index in range(5):
        file = tmp_path / f"i{index}.png"
        cv2.imwrite(str(file), np.full((60, 80), 100 + index, dtype=np.uint8))
        ok = index < 4
        rows.append({"image_id": f"i{index}", "path": str(file), "dataset": "d", "sensor": "s", "pai": "bona_fide", "duplicate_of": None,
                     "decode_status": "ok", "seg_status": "ok" if ok else "failed", "pupil_x": 40.0, "pupil_y": 30.0, "pupil_r": 8.0,
                     "iris_x": 40.0, "iris_y": 30.0, "iris_r": 20.0, "crop_side": 50.0, "pad_fraction": 0.0})
    write_parquet(pd.DataFrame(rows), paths.manifest)
    config = ChecksConfig("t", tmp_path, 0, ("qc",), HookSettings((), 1, 1, 1e-6, 1e-5), ResourceSettings((), 0.85), SmokeSettings("x", 1),
                          QcSettings(3, 2, 32, 2))
    assert check_qc(config, paths)
    sheet = cv2.imread(str(paths.qc / "d__s__bona_fide.png"))
    assert sheet.shape == (2 * 32, 2 * 32, 3)                    # 3 sampled + 1 failure = 4 tiles in a 2 x 2 grid
    summary = pd.read_parquet(paths.checks / "qc.parquet")
    assert summary.failure_rate.iloc[0] == 0.2 and summary.images.iloc[0] == 5
