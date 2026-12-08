"""Scan every source folder and record what is on disk, without interpreting it."""

import logging
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pandas as pd
import torch
from PIL import Image, ImageChops

from common.io import write_parquet, write_text
from common.paths import RunPaths
from dataprep.config import DatasetRules, DataprepConfig
from dataprep.explore_report import render_report

BIT_DEPTH = {"1": 1, "L": 8, "P": 8, "LA": 8, "RGB": 8, "RGBA": 8, "CMYK": 8,
             "I;16": 16, "I;16L": 16, "I;16B": 16, "I": 32, "F": 32}
IMAGE_FIELDS = dict.fromkeys(
    ("file_format", "width", "height", "mode", "bit_depth", "channels", "channels_identical", "jpeg_quality", "error")
)
STANDARD_LUMINANCE_TABLE = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]
NAME_SEPARATORS = re.compile(r"[_\-. ]+")


def run_explore(config: DataprepConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """Write explore/report.md, files.parquet, folders.parquet and tokens.parquet."""
    files = pd.concat(
        [scan_source(config.datasets_root, rules, config.explore.check_channels, logger) for rules in config.datasets], ignore_index=True
    )
    folders = summarise_folders(files)
    tokens = count_tokens(files)
    paths.explore.mkdir(parents=True, exist_ok=True)
    write_parquet(files, paths.explore / "files.parquet")
    write_parquet(folders, paths.explore / "folders.parquet")
    write_parquet(tokens, paths.explore / "tokens.parquet")
    report = render_report(config, files, folders, tokens, free_disk=shutil.disk_usage(paths.explore).free,
                           gpu=gpu_memory())
    write_text(report, paths.explore / "report.md")
    logger.info("explored %d files (%d images) in %d source folders", len(files), files.is_image.sum(), len(config.datasets))


def scan_source(datasets_root: Path, rules: DatasetRules, check_channels: bool, logger: logging.Logger) -> pd.DataFrame:
    """One row per file under the source folder; image files also get their properties."""
    root = datasets_root / rules.root
    if not root.is_dir():
        raise FileNotFoundError(f"source folder not found: {root}")
    image_extensions = {extension.lower() for extension in rules.extensions}
    file_paths = sorted(path for path in root.rglob("*") if path.is_file())
    logger.info("%s: scanning %d files", rules.name, len(file_paths))
    with ThreadPoolExecutor() as pool:
        rows = list(pool.map(lambda path: file_record(rules.name, root, path, image_extensions, check_channels), file_paths))
    return pd.DataFrame(rows).astype(
        {"width": "Int64", "height": "Int64", "bit_depth": "Int64", "channels": "Int64",
         "channels_identical": "boolean", "jpeg_quality": "Int64"}
    )


def file_record(source: str, root: Path, path: Path, image_extensions: set[str], check_channels: bool) -> dict:
    extension = path.suffix.lower()
    is_image = extension in image_extensions
    return {
        "source": source,
        "path": path.relative_to(root).as_posix(),
        "extension": extension,
        "size_bytes": path.stat().st_size,
        "is_image": is_image,
        **(image_properties(path, check_channels) if is_image else IMAGE_FIELDS),
    }


def image_properties(path: Path, check_channels: bool) -> dict:
    """Format, size, mode, bit depth, channel count and JPEG quality from the file header; channel sameness only if asked."""
    properties = dict(IMAGE_FIELDS)
    try:
        with Image.open(path) as image:
            properties.update(
                file_format=image.format, width=image.width, height=image.height, mode=image.mode,
                bit_depth=BIT_DEPTH.get(image.mode), channels=len(image.getbands()),
            )
            if check_channels and image.mode in ("RGB", "RGBA"):
                properties["channels_identical"] = channels_identical(image)
            if image.format == "JPEG":
                properties["jpeg_quality"] = estimate_jpeg_quality(image.quantization[0])
    except Exception as error:  # an unreadable file is a finding for the report, not a failure of the scan
        properties["error"] = f"{type(error).__name__}: {error}"
    return properties


def channels_identical(image: Image.Image) -> bool:
    first, *others = image.split()[:3]
    return all(ImageChops.difference(first, other).getbbox() is None for other in others)


def estimate_jpeg_quality(table: list[int]) -> int:
    """The quality (1-100) whose libjpeg luminance table is closest to this one; the order of values is ignored."""
    observed = sorted(table)

    def distance(quality: int) -> int:
        scale = 5000 // quality if quality < 50 else 200 - 2 * quality
        scaled = sorted(min(max((value * scale + 50) // 100, 1), 255) for value in STANDARD_LUMINANCE_TABLE)
        return sum(abs(a - b) for a, b in zip(observed, scaled))

    return min(range(1, 101), key=distance)


def summarise_folders(files: pd.DataFrame) -> pd.DataFrame:
    """One row per folder at every depth, counting all files below it and their extensions."""
    extensions: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for source, path, extension in zip(files.source, files.path, files.extension):
        folder_parts = PurePosixPath(path).parts[:-1]
        for depth in range(len(folder_parts) + 1):
            extensions[(source, "/".join(folder_parts[:depth]))][extension or "(none)"] += 1
    rows = [
        {"source": source, "folder": folder or ".", "depth": len(folder.split("/")) if folder else 0,
         "n_files": sum(counts.values()), "extensions": ", ".join(f"{name}:{n}" for name, n in sorted(counts.items()))}
        for (source, folder), counts in sorted(extensions.items())
    ]
    return pd.DataFrame(rows, columns=["source", "folder", "depth", "n_files", "extensions"])


def count_tokens(files: pd.DataFrame) -> pd.DataFrame:
    """How often each name token occurs in image file names, per source folder and depth."""
    counts: Counter = Counter()
    images = files[files.is_image]
    for source, path in zip(images.source, images.path):
        *folders, name = PurePosixPath(path).parts
        for token in filter(None, NAME_SEPARATORS.split(name)):
            counts[(source, len(folders), token)] += 1
    table = pd.DataFrame([(*key, n) for key, n in counts.items()], columns=["source", "depth", "token", "count"])
    return table.sort_values(["source", "depth", "count"], ascending=[True, True, False], ignore_index=True)


def gpu_memory() -> tuple[str, int] | None:
    """Name and total memory in bytes of the first GPU, or None without one."""
    if not torch.cuda.is_available():
        return None
    device = torch.cuda.get_device_properties(0)
    return device.name, device.total_memory
