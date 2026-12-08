"""Compare two circle-network checkpoints on the same images: numbers only, no pictures.

Both runs use the same mask net and failure rule. Circles are compared in the 640 x 480 frame the networks work in.
Per-image numbers go to checks/circle_weights_comparison.csv beside the manifest; the summary is printed.

    python -m checks.compare_circle_weights runs/sample_v1/manifest.parquet
"""

import argparse
import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from common.config import load_config
from preprocess.config import PreprocessConfig
from preprocess.decode import decode_image
from preprocess.segment import failure_reason, load_recogniser

CHECKPOINTS = ("resnet18-1543-0.047488-maskIoU-0.934494.pth", "resnet18-027-0.008222-maskIoU-0.967159.pth")
TOP = 10


def circles_and_reason(recogniser, pixels: np.ndarray, rule) -> dict:
    mask, pupil, iris = recogniser.segment_and_circApprox(recogniser.fix_image(Image.fromarray(pixels)))
    return {"pupil": pupil, "iris": iris, "reason": failure_reason(mask, pupil, iris, rule) or "ok"}


def compare(manifest_path: Path, limit: int | None) -> pd.DataFrame:
    config = load_config(Path(__file__).parents[1] / "preprocess" / "config.yaml", PreprocessConfig)
    manifest = pd.read_parquet(manifest_path)
    images = manifest[manifest.duplicate_of.isna() & (manifest.decode_status == "ok")]
    images = images.head(limit) if limit else images
    cuda = torch.cuda.is_available()
    recognisers = [load_recogniser(dataclasses.replace(config.segmenter, circle_weights=name, cuda=cuda)) for name in CHECKPOINTS]
    rows = []
    for row in images.itertuples():
        pixels = decode_image(Path(row.path)).pixels
        a, b = (circles_and_reason(recogniser, pixels, config.failure_rule) for recogniser in recognisers)
        rows.append({
            "image_id": row.image_id, "dataset": row.dataset, "pai": row.pai, "label": row.label,
            "reason_a": a["reason"], "reason_b": b["reason"],
            "iris_r_a": a["iris"][2], "iris_r_b": b["iris"][2],
            "iris_r_diff": abs(a["iris"][2] - b["iris"][2]),
            "iris_centre_diff": math.dist(a["iris"][:2], b["iris"][:2]),
            "pupil_r_diff": abs(a["pupil"][2] - b["pupil"][2]),
            "pupil_centre_diff": math.dist(a["pupil"][:2], b["pupil"][:2]),
        })
    return pd.DataFrame(rows)


def summarise(result: pd.DataFrame) -> None:
    print(f"images: {len(result)}   A = {CHECKPOINTS[0]}   B = {CHECKPOINTS[1]}")
    for side in "ab":
        print(f"failures with {side.upper()}: {(result['reason_' + side] != 'ok').sum()}", result["reason_" + side].value_counts().drop("ok", errors="ignore").to_dict())
    print("failures by dataset x PAI (A / B):")
    by_cell = result.assign(fail_a=result.reason_a != "ok", fail_b=result.reason_b != "ok").groupby(["dataset", "pai"], dropna=False)[["fail_a", "fail_b"]].agg(["sum", "count"])
    print(by_cell.to_string())
    differences = ["iris_r_diff", "iris_centre_diff", "pupil_r_diff", "pupil_centre_diff"]
    print("A vs B difference in 640 x 480 pixels:")
    print(result[differences].describe(percentiles=[0.5, 0.95]).loc[["mean", "50%", "95%", "max"]].round(2).to_string())
    print(f"images where A and B disagree on failing: {((result.reason_a != 'ok') != (result.reason_b != 'ok')).sum()}")
    print(f"largest iris-centre disagreements (image_id, px): {result.nlargest(TOP, 'iris_centre_diff')[['image_id', 'iris_centre_diff']].round(1).values.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N usable images")
    arguments = parser.parse_args()
    result = compare(arguments.manifest, arguments.limit)
    output = arguments.manifest.parent / "checks" / "circle_weights_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    summarise(result)
    print(f"per-image numbers: {output}")


if __name__ == "__main__":
    main()
