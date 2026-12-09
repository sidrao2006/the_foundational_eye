"""Settings of probing/config.yaml."""

from dataclasses import dataclass
from pathlib import Path

from common.config import RunSettings


@dataclass(frozen=True)
class ModelSpec:
    adapter: str                          # dino_hub, open_clip_vit or timm_vit
    sha256: str = ""                      # pin of the weight file; empty until the first hook run records it
    repo: str | None = None               # dino_hub: torch.hub repository (GitHub name with commit)
    code: Path | None = None              # dino_hub: local clone of the repository, used with `weights` (DINOv3)
    entry: str | None = None              # dino_hub: hub entry point
    arch: str | None = None               # open_clip_vit, timm_vit: architecture name
    pretrained: str | None = None         # open_clip_vit: pretrained tag
    weights: Path | None = None           # weight file, when not downloaded by the library
    url: str | None = None                # where to download `weights` from when the file is missing; needs a sha256 pin
    random_init_seed: int | None = None   # timm_vit: build untrained with this seed


@dataclass(frozen=True)
class SplitSettings:
    p1_folds: int
    p2_bona_fide_test_share: float
    mlp_val_share: float


@dataclass(frozen=True)
class ExtractionSettings:
    batch_size: int
    loader_workers: int


@dataclass(frozen=True)
class LogregSettings:
    c_grid: tuple[float, ...]
    max_iter: int
    history: int
    tol_grad: float
    chunk_rows: int


@dataclass(frozen=True)
class MlpSettings:
    hidden: int
    lr: float
    batch: int
    max_epochs: int
    plateau_patience: int
    plateau_factor: float
    seeds: tuple[int, ...]
    all_patch_depths: tuple[float, ...]   # relative depths at which the all-patch MLP is run


@dataclass(frozen=True)
class ProbeFreeSettings:
    knn_k: int


@dataclass(frozen=True)
class CropAblationSettings:
    models: tuple[str, ...]
    factors: tuple[float, ...]


@dataclass(frozen=True)
class PostAttentionSettings:
    model: str | None


@dataclass(frozen=True)
class ProbingConfig(RunSettings):
    models: dict[str, ModelSpec]          # order is the run order
    splits: SplitSettings
    extraction: ExtractionSettings
    logreg: LogregSettings
    mlp: MlpSettings
    probe_free: ProbeFreeSettings
    crop_ablation: CropAblationSettings
    post_attention: PostAttentionSettings
