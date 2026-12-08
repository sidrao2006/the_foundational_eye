"""Helpers shared by packages that read the manifest."""

import pandas as pd


def included_images(manifest: pd.DataFrame) -> pd.DataFrame:
    """Images the study uses: first copies only, decoded as NIR greyscale, with a good iris segmentation."""
    keep = manifest.duplicate_of.isna() & (manifest.decode_status == "ok") & (manifest.seg_status == "ok")
    return manifest[keep]
