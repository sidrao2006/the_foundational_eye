"""Settings of dataprep/config.yaml."""

from dataclasses import dataclass, field
from pathlib import Path

from common.config import RunSettings


@dataclass(frozen=True)
class MetadataJoin:
    file: str                     # CSV, relative to the dataset root
    key: str                      # its column holding the image file name, or its path under the root
    columns: dict[str, str]       # its column name -> manifest field
    match: str = "name"           # "name": key is the file name; "path": key is the path under the root


@dataclass(frozen=True)
class DatasetRules:
    name: str                     # this source folder; unique
    root: str                     # folder path under datasets_root
    extensions: tuple[str, ...]   # image file extensions
    dataset: str | None = None    # the study dataset this source belongs to; defaults to name
    subject_namespace: str | None = None   # subjects with the same namespace and ID are one person; defaults to dataset
    path_pattern: str | None = None
    value_maps: dict[str, dict[str, str]] = field(default_factory=dict)
    constants: dict[str, str] = field(default_factory=dict)
    metadata_join: MetadataJoin | None = None
    subject_fallback: str | None = None

    @property
    def dataset_name(self) -> str:
        return self.dataset or self.name

    @property
    def namespace(self) -> str:
        return self.subject_namespace or self.dataset_name


@dataclass(frozen=True)
class ProjectionModel:
    name: str
    blocks: int
    tokens: int
    patches: int
    width: int


@dataclass(frozen=True)
class ExploreSettings:
    top_tokens: int
    gpu_fraction: float
    check_channels: bool          # decode colour images fully to test whether their channels are identical
    projection_models: tuple[ProjectionModel, ...]


@dataclass(frozen=True)
class CharacteriseSettings:
    images_per_subject_flag_ratio: float


@dataclass(frozen=True)
class DataprepConfig(RunSettings):
    datasets_root: Path
    datasets: tuple[DatasetRules, ...]
    explore: ExploreSettings
    characterise: CharacteriseSettings
