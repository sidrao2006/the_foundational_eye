"""A small fake dataset folder and its dataprep config, for tests."""

import numpy as np
from PIL import Image

from common.paths import RunPaths
from dataprep.config import (CharacteriseSettings, DataprepConfig, DatasetRules, ExploreSettings, MetadataJoin,
                             ProjectionModel)

TOY_FILES = ["A/Soft/001_L_1.png", "A/Soft/001_R_1.png", "A/Textured/002_L_1.png",
             "B/Soft/003_L_1.png", "B/Soft/003_R_1.png", "misc/notes.png"]
KIDS_FILES = ["s1/a.png", "s1/b.png", "s2/c.png"]
KIDS_LABELS = "file,kind\na.png,bona_fide\nb.png,print\nc.png,bona_fide\n"


def make_toy_config(tmp_path, images_per_subject_flag_ratio: float = 1.2) -> tuple[DataprepConfig, RunPaths]:
    """Write the fake datasets 'toy' (pattern rules and value maps) and 'kids' (metadata join, subject fallback)."""
    root = tmp_path / "datasets"
    for dataset, names in (("toy", TOY_FILES), ("kids", KIDS_FILES)):
        for index, name in enumerate(names):
            path = root / dataset / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shift = 100 if dataset == "kids" else 0
            Image.fromarray((np.arange(48, dtype=np.uint8) + 7 * index + shift).reshape(6, 8)).save(path)
    (root / "kids" / "labels.csv").write_text(KIDS_LABELS)
    toy = DatasetRules(
        name="toy", root="toy", extensions=(".png",),
        path_pattern=r"(?P<sensor>[^/]+)/(?P<pai>[^/]+)/(?P<subject>\d+)_(?P<eye>[LR])_\d+\.png",
        value_maps={"pai": {"Soft": "bona_fide", "Textured": "textured_lens"}, "eye": {"L": "left", "R": "right"}},
    )
    kids = DatasetRules(
        name="kids", root="kids", extensions=(".png",), path_pattern=r"[^/]+/[^/]+\.png",
        constants={"sensor": "Cross"}, subject_fallback="session",
        metadata_join=MetadataJoin(file="labels.csv", key="file", columns={"kind": "pai"}),
    )
    config = DataprepConfig(
        run_name="t", runs_root=tmp_path / "runs", seed=0, steps=("explore",), datasets_root=root,
        datasets=(toy, kids),
        explore=ExploreSettings(top_tokens=5, gpu_fraction=0.85, check_channels=True,
                                projection_models=(ProjectionModel("B/16", blocks=12, tokens=201, patches=196, width=768),)),
        characterise=CharacteriseSettings(images_per_subject_flag_ratio=images_per_subject_flag_ratio),
    )
    return config, RunPaths.of(config.runs_root, config.run_name)
