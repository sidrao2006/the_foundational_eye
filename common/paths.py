"""Every output path of a run, under runs_root/run_name."""

from dataclasses import dataclass
from pathlib import Path

MAIN_CROP_FACTOR = 1.25      # the crops every model is probed on; equals crop.factor in preprocess/config.yaml (checks/unit/test_paths.py)


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @classmethod
    def of(cls, runs_root: Path, run_name: str) -> "RunPaths":
        return cls(runs_root / run_name)

    @property
    def explore(self) -> Path:
        return self.root / "explore"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.parquet"

    @property
    def confound_table(self) -> Path:
        return self.root / "confound_table.csv"

    @property
    def images_per_subject(self) -> Path:
        return self.root / "images_per_subject.csv"

    def crops(self, factor: float) -> Path:
        return self.root / "crops" / str(factor)

    @property
    def qc(self) -> Path:
        return self.root / "qc"

    @property
    def splits(self) -> Path:
        return self.root / "splits.parquet"

    @property
    def sanity(self) -> Path:
        return self.root / "sanity"

    @property
    def checks(self) -> Path:
        return self.root / "checks"

    def features(self, model: str) -> Path:
        return self.root / "features" / model

    def results(self, model: str) -> Path:
        return self.root / "results" / model

    @property
    def metadata_results(self) -> Path:
        return self.root / "results" / "metadata"

    def ablation(self, crop_factor: float) -> Path:
        return self.root / "ablation" / f"crop_{crop_factor}"

    def post_attention(self, model: str) -> Path:
        return self.root / "post_attention" / model

    @property
    def analysis(self) -> Path:
        return self.root / "analysis"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def logs(self) -> Path:
        return self.root / "logs"


def require(*paths: Path) -> None:
    """Stop with a clear message when an input written by an earlier package is missing."""
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("run the earlier package first; missing: " + ", ".join(missing))
