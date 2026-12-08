"""One sequential pass over the manifest: decode, segment, crop and resize, save. Resumes where it stopped."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common.io import atomic_path, read_parquet, write_parquet
from common.paths import RunPaths, require
from common.seeding import derived_rng
from common.tables import included_images
from preprocess.config import PreprocessConfig
from preprocess.crop import crop_iris
from preprocess.decode import decode_image
from preprocess.segment import IrisSegmenter, load_recogniser

CIRCLE_COLUMNS = ("pupil_x", "pupil_y", "pupil_r", "iris_x", "iris_y", "iris_r")
STATS_COLUMNS = ("intensity_mean", "intensity_std", "sharpness", "jpeg_quality")
CROP_COLUMNS = ("crop_factor", "crop_side", "scale", "pad_fraction")
RESULT_COLUMNS = ("decode_status", *STATS_COLUMNS, *CIRCLE_COLUMNS, "seg_status", "seg_reason", *CROP_COLUMNS, "png_path")
TEXT_COLUMNS = ("decode_status", "seg_status", "seg_reason", "png_path")


def run_crops(config: PreprocessConfig, paths: RunPaths, logger: logging.Logger, segmenter: IrisSegmenter | None = None) -> None:
    """Fill the preprocess columns of manifest.parquet; images whose crop already exists are skipped."""
    require(paths.manifest)
    manifest = with_result_columns(read_parquet(paths.manifest))
    pending = pending_images(manifest, config)
    logger.info("%d images to process, %d already done or left out", len(pending), len(manifest) - len(pending))
    if len(pending) == 0:
        return
    segmenter = segmenter or IrisSegmenter(load_recogniser(config.segmenter), config.failure_rule)
    for done, index in enumerate(pending, start=1):
        row = manifest.loc[index]
        for column, value in process_image(row, segmenter, config, paths).items():
            manifest.at[index, column] = value
        if done % config.checkpoint_every == 0:
            write_parquet(manifest, paths.manifest)
            logger.info("%d / %d images", done, len(pending))
    write_parquet(manifest, paths.manifest)
    logger.info("decode: %s | segmentation: %s", _counts(manifest.decode_status), _counts(manifest.seg_status))


def run_ablation_crops(config: PreprocessConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """Re-crop every included image at each ablation factor from its stored circles; the manifest is not changed."""
    manifest = read_parquet(paths.manifest)
    images = included_images(manifest)
    for factor in config.ablation_crop_factors:
        written = 0
        for row in images.itertuples():
            target = crop_path(paths, factor, row.dataset, row.image_id)
            if not target.exists():
                decoded = decode_image(Path(row.path))
                crop = crop_iris(decoded.pixels, (row.iris_x, row.iris_y, row.iris_r), factor,
                                 config.crop.pad_value, config.crop.out_size)
                save_png(crop.pixels, target)
                written += 1
        logger.info("crop factor %s: %d written, %d already present", factor, written, len(images) - written)


def process_image(row: pd.Series, segmenter: IrisSegmenter, config: PreprocessConfig, paths: RunPaths) -> dict:
    """The manifest columns for one image; the crop is saved only when decoding and segmentation both succeed."""
    decoded = decode_image(Path(row.path))
    result: dict = {"decode_status": decoded.status}
    if decoded.status != "ok":
        return result
    result.update(decoded.stats)
    segmentation = segmenter.segment(decoded.pixels)
    result.update(seg_status=segmentation.status, seg_reason=segmentation.reason)
    if segmentation.status != "ok":
        return result
    result.update(zip(CIRCLE_COLUMNS, (*segmentation.pupil, *segmentation.iris)))
    crop = crop_iris(decoded.pixels, segmentation.iris, config.crop.factor, config.crop.pad_value, config.crop.out_size)
    target = crop_path(paths, config.crop.factor, row.dataset, row.image_id)
    save_png(crop.pixels, target)
    result.update(crop_factor=config.crop.factor, crop_side=crop.side, scale=crop.scale,
                  pad_fraction=crop.pad_fraction, png_path=str(target))
    if decoded.flags:
        result["flags"] = list(row["flags"]) + [flag for flag in decoded.flags if flag not in row["flags"]]
    return result


def with_result_columns(manifest: pd.DataFrame) -> pd.DataFrame:
    """Add the preprocess columns that are not there yet, empty."""
    for column in RESULT_COLUMNS:
        if column not in manifest:
            manifest[column] = pd.Series([None] * len(manifest), dtype=object if column in TEXT_COLUMNS else "float64")
    return manifest


def pending_images(manifest: pd.DataFrame, config: PreprocessConfig) -> pd.Index:
    """Rows still to do: first copies without a finished crop or a recorded failure, limited to the sample if one is set."""
    candidates = manifest[manifest.duplicate_of.isna()]
    if config.sample_per_cell is not None:
        cells = [cell.sample(min(len(cell), config.sample_per_cell), random_state=_cell_seed(config.seed, cell))
                 for _, cell in candidates.groupby(["dataset", "sensor", "label"])]
        candidates = pd.concat(cells)
    finished = candidates.png_path.map(lambda path: isinstance(path, str) and Path(path).exists())
    failed = candidates.decode_status.isin(["visible_light", "unreadable"]) | candidates.seg_status.isin(["failed_quality", "empty_mask"])
    return candidates.index[~(finished | failed)]


def _cell_seed(seed: int, cell: pd.DataFrame) -> int:
    first = cell.iloc[0]
    return int(derived_rng(seed, "preprocess_sample", first.dataset, str(first.sensor), int(first.label)).integers(2**31))


def crop_path(paths: RunPaths, factor: float, dataset: str, image_id: str) -> Path:
    return paths.crops(factor) / dataset / f"{image_id}.png"


def save_png(pixels: np.ndarray, target: Path) -> None:
    with atomic_path(target) as temporary:
        Image.fromarray(pixels).save(temporary, format="PNG")


def _counts(values: pd.Series) -> str:
    return ", ".join(f"{value}:{n}" for value, n in values.value_counts().items())
