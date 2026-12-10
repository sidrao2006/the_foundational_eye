"""Contact sheets for reviewing the segmentation by eye: one PNG per dataset x sensor x PAI cell.

Each tile is a sampled image with the pupil and iris circles and the crop box drawn on it; failed segmentations
are added at the end of the sheet with a red frame. The sheets are written on the computer that holds the data and
are meant for the person running the study to look at; the report gives counts only.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from checks.config import ChecksConfig, QcSettings
from checks.report import result
from common.io import atomic_path, read_parquet
from common.paths import RunPaths, require
from common.seeding import derived_rng
from preprocess.decode import decode_image

GREEN, BLUE, YELLOW, RED = (0, 200, 0), (255, 120, 0), (0, 220, 220), (0, 0, 255)


def check_qc(config: ChecksConfig, paths: RunPaths) -> list[dict]:
    """Write one contact sheet per cell; report the segmentation failures overall and in the worst cell. Nothing to fail: a human looks at the sheets."""
    require(paths.manifest)
    manifest = read_parquet(paths.manifest)
    manifest = manifest[manifest.duplicate_of.isna() & (manifest.decode_status == "ok")]
    cells = []
    for (dataset, sensor, pai), cell in manifest.groupby(["dataset", "sensor", "pai"], dropna=False):
        sheet = contact_sheet(cell, config.qc, derived_rng(config.seed, "qc", str(dataset), str(sensor), str(pai)))
        name = "__".join(str(part).replace("/", "-") for part in (dataset, sensor, pai))
        with atomic_path(paths.qc / f"{name}.png") as temporary:
            temporary.write_bytes(cv2.imencode(".png", sheet)[1].tobytes())
        cells.append((name, len(cell), int((cell.seg_status != "ok").sum())))
    images, failed = sum(n for _, n, _ in cells), sum(f for _, _, f in cells)
    worst = max(cells, key=lambda cell: cell[2] / cell[1])
    return [result("segmentation failures", f"{failed} of {images} images", None),
            result("worst cell", f"{worst[0]}: {worst[2]} of {worst[1]}", None),
            result("contact sheets", f"{len(cells)} written to {paths.qc}", None, "look at them yourself")]


def contact_sheet(cell: pd.DataFrame, settings: QcSettings, rng: np.random.Generator) -> np.ndarray:
    """Tiles in a grid: sampled segmented images first, then failures."""
    good, failed = cell[cell.seg_status == "ok"], cell[cell.seg_status != "ok"]
    sample = good.iloc[np.sort(rng.permutation(len(good))[: settings.images_per_cell])]
    shown = pd.concat([sample, failed.iloc[: settings.failures_per_cell]])
    tiles = [tile(row, settings.thumbnail) for row in shown.itertuples()]
    blank = np.zeros_like(tiles[0])
    rows = [tiles[i:i + settings.columns] for i in range(0, len(tiles), settings.columns)]
    return np.vstack([np.hstack(row + [blank] * (settings.columns - len(row))) for row in rows])


def tile(row, side: int) -> np.ndarray:
    """One image scaled to fit a side x side tile, with its circles and crop box in the original geometry."""
    decoded = decode_image(Path(row.path))
    if decoded.pixels is None:
        return np.full((side, side, 3), 60, dtype=np.uint8)
    pixels = decoded.pixels
    scale = side / max(pixels.shape)
    small = cv2.cvtColor(cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    if row.seg_status == "ok":
        for (x, y, r), colour in (((row.pupil_x, row.pupil_y, row.pupil_r), GREEN), ((row.iris_x, row.iris_y, row.iris_r), BLUE)):
            cv2.circle(small, (round(x * scale), round(y * scale)), max(round(r * scale), 1), colour, 1)
        half = row.crop_side / 2
        cv2.rectangle(small, (round((row.iris_x - half) * scale), round((row.iris_y - half) * scale)),
                      (round((row.iris_x + half) * scale), round((row.iris_y + half) * scale)), YELLOW, 1)
    else:
        cv2.rectangle(small, (0, 0), (small.shape[1] - 1, small.shape[0] - 1), RED, 2)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small
    return canvas
