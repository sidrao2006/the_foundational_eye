"""Settings of checks/config.yaml. The model list and weight pins come from probing/config.yaml."""

from dataclasses import dataclass

from common.config import RunSettings


@dataclass(frozen=True)
class HookSettings:
    models: tuple[str, ...]           # models whose hook checks run
    batch: int                        # images per forward pass inside the checks
    sanity_images: int                # size of the stratified sanity batch
    input_tolerance: float            # check 1a
    tolerance: float                  # checks 1c to 1f and 3


@dataclass(frozen=True)
class ResourceSettings:
    models: tuple[str, ...]
    gpu_fraction: float               # share of free GPU memory the all-patch matrix may take


@dataclass(frozen=True)
class SmokeSettings:
    model: str
    images: int                       # stratified by dataset and class
    images_per_subject: int           # at most this many images of one subject, so the sample spans many subjects


@dataclass(frozen=True)
class QcSettings:
    images_per_cell: int              # seeded sample of segmented images per dataset x sensor x PAI cell
    failures_per_cell: int            # failed segmentations added to the sheet, at most
    thumbnail: int                    # side of one tile in pixels
    columns: int


@dataclass(frozen=True)
class ChecksConfig(RunSettings):
    hooks: HookSettings
    resources: ResourceSettings
    smoke: SmokeSettings
    qc: QcSettings
