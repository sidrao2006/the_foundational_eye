"""Turn the explore tables into explore/report.md."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from dataprep.config import DataprepConfig, ProjectionModel

METADATA_EXTENSIONS = (".csv", ".txt", ".xlsx", ".json")
METADATA_PEEKS_PER_DATASET = 20
GIGABYTE = 1e9


def render_report(
    config: DataprepConfig, files: pd.DataFrame, folders: pd.DataFrame, tokens: pd.DataFrame,
    free_disk: int, gpu: tuple[str, int] | None,
) -> str:
    images = files[files.is_image]
    sections = {
        "Scale": scale_table(files),
        "Image properties": properties_table(images),
        "Most common resolutions": resolution_table(images),
        "Images that could not be read": unreadable_list(images),
        "Folder structure (depth 0 to 2)": _markdown_table(folders[folders.depth <= 2].groupby("source").head(40)),
        "File-name tokens": token_lines(tokens, config.explore.top_tokens),
        "Metadata files": metadata_listing(config, files),
        "Storage and memory projections": projection_section(config, len(images), free_disk, gpu),
    }
    parts = ["# Explore report", "Counts only; nothing here is interpreted. Full tables are in files.parquet, "
             "folders.parquet and tokens.parquet beside this report."]
    parts += [f"## {title}\n\n{body}" for title, body in sections.items()]
    return "\n\n".join(parts) + "\n"


def scale_table(files: pd.DataFrame) -> str:
    grouped = files.groupby("source")
    table = pd.DataFrame({
        "files": grouped.size(),
        "images": grouped.is_image.sum(),
        "image_gigabytes": (files.size_bytes.where(files.is_image, 0).groupby(files.source).sum() / GIGABYTE).round(2),
    })
    return _markdown_table(table.reset_index())


def properties_table(images: pd.DataFrame) -> str:
    rgb = images[images["mode"].isin(["RGB", "RGBA"])]
    table = pd.DataFrame({
        "formats": images.groupby("source").file_format.agg(_counts),
        "modes": images.groupby("source")["mode"].agg(_counts),
        "bit_depths": images.groupby("source").bit_depth.agg(_counts),
        "rgb_images": rgb.groupby("source").size(),
        "rgb_with_differing_channels": rgb[rgb.channels_identical == False].groupby("source").size(),  # noqa: E712
        "jpeg_quality_min_median_max": images.groupby("source").jpeg_quality.agg(_quality_range),
    }).fillna({"rgb_images": 0})
    return _markdown_table(table.reset_index())


def differing_channels(rgb: pd.DataFrame) -> pd.Series:
    """Per source, how many colour images have differing channels; 'not checked' when explore did not decode them."""
    checked = rgb.channels_identical.notna()
    differing = rgb[checked & (rgb.channels_identical == False)].groupby("source").size()  # noqa: E712
    per_source = rgb.groupby("source").size().index.to_series().map(differing).fillna(0).astype(int)
    unchecked = ~checked.groupby(rgb.source).any()
    return per_source.astype(str).where(~unchecked, "not checked")


def resolution_table(images: pd.DataFrame) -> str:
    counts = images.groupby(["source", "width", "height"]).size().rename("images").reset_index()
    top = counts.sort_values(["source", "images"], ascending=[True, False]).groupby("source").head(10)
    return _markdown_table(top)


def unreadable_list(images: pd.DataFrame) -> str:
    failed = images[images.error.notna()]
    if failed.empty:
        return "None."
    lines = [f"{len(failed)} images failed to open: " + _counts(failed.source) + "."]
    lines += [f"- `{row.source}/{row.path}`: {row.error}" for row in failed.head(20).itertuples()]
    return "\n".join(lines)


def token_lines(tokens: pd.DataFrame, top: int) -> str:
    lines = []
    for (source, depth), group in tokens.groupby(["source", "depth"]):
        common = ", ".join(f"{row.token} ({row.count})" for row in group.head(top).itertuples())
        lines.append(f"**{source}, folder depth {depth}** ({len(group)} distinct tokens): {common}")
    return "\n\n".join(lines)


def metadata_listing(config: DataprepConfig, files: pd.DataFrame) -> str:
    roots = {rules.name: config.datasets_root / rules.root for rules in config.datasets}
    metadata = files[files.extension.isin(METADATA_EXTENSIONS)]
    blocks = []
    for source, group in metadata.groupby("source"):
        blocks.append(f"**{source}**: {len(group)} metadata files ({_counts(group.extension)}).")
        for row in group.head(METADATA_PEEKS_PER_DATASET).itertuples():
            blocks.append(f"`{row.path}`\n```\n{peek_metadata_file(roots[source] / row.path)}\n```")
    return "\n\n".join(blocks) or "None."


def peek_metadata_file(path: Path) -> str:
    """Column names and the first five rows (or lines) of a metadata file."""
    try:
        if path.suffix == ".csv":
            return pd.read_csv(path, nrows=5, sep=None, engine="python").to_string()
        if path.suffix == ".xlsx":
            return pd.read_excel(path, nrows=5).to_string()
        if path.suffix == ".json":
            return json.dumps(json.loads(path.read_text()), indent=1)[:600]
        return "\n".join(path.read_text(errors="replace").splitlines()[:5])
    except Exception as error:  # a file that cannot be previewed is still worth listing
        return f"could not be read: {type(error).__name__}: {error}"


def projection_section(config: DataprepConfig, n_images: int, free_disk: int, gpu: tuple[str, int] | None) -> str:
    gpu_line = f"GPU: {gpu[0]}, {gpu[1] / GIGABYTE:.0f} GB" if gpu else "GPU: none visible on this computer"
    rows = [projection_row(model, n_images, free_disk, gpu, config.explore.gpu_fraction)
            for model in config.explore.projection_models]
    return (f"{n_images} images (every readable or unreadable image file; the manifest will include fewer).\n\n"
            f"Free disk under runs_root: {free_disk / GIGABYTE:.0f} GB. {gpu_line}.\n\n"
            + _markdown_table(pd.DataFrame(rows)))


def projection_row(
    model: ProjectionModel, n_images: int, free_disk: int, gpu: tuple[str, int] | None, gpu_fraction: float,
) -> dict:
    """Bytes of one fp32 buffer block, two blocks at peak, the pooled fp16 store, and the all-patch fp16 matrix."""
    block = n_images * model.tokens * model.width * 4
    pooled = (model.blocks + 1) * n_images * model.width * 2 * 2
    all_patches = n_images * model.patches * model.width * 2
    notes = []
    if 2 * block + pooled > free_disk:
        notes.append("two blocks + pooled store exceed free disk")
    if gpu and all_patches > gpu_fraction * gpu[1]:
        notes.append(f"all-patch matrix exceeds {gpu_fraction:.0%} of GPU memory")
    return {
        "model": model.name, "one_block_gb": round(block / GIGABYTE, 1), "two_block_peak_gb": round(2 * block / GIGABYTE, 1),
        "pooled_store_gb": round(pooled / GIGABYTE, 1), "all_patch_fp16_gb": round(all_patches / GIGABYTE, 1),
        "marked": "; ".join(notes) or "fits",
    }


def _counts(values: pd.Series) -> str:
    return ", ".join(f"{value}:{n}" for value, n in Counter(values.dropna()).most_common())


def _quality_range(values: pd.Series) -> str:
    values = values.dropna()
    return f"{values.min()} / {int(values.median())} / {values.max()}" if len(values) else ""


def _markdown_table(table: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, table.columns)) + " |"
    divider = "|" + "---|" * len(table.columns)
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, divider, *rows])
