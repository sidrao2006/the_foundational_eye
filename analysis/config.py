"""Settings of the analysis package."""

from dataclasses import dataclass

from common.config import RunSettings


@dataclass(frozen=True)
class BootstrapSettings:
    n_resamples: int
    level: float                      # width of the percentile interval, e.g. 0.95
    levels: tuple[str, ...]           # "image" (primary) and "subject" (secondary); the first decides hypothesis tests


@dataclass(frozen=True)
class HypothesisSettings:
    min_gap: float                    # smallest point gap in D-EER that counts, as a fraction (0.02 = 2 percentage points)
    probe: str                        # probe the hypotheses are judged on
    clip_like_models: tuple[str, ...] # models whose CLS token is trained differently; printed beside H2 rows


@dataclass(frozen=True)
class AnalysisConfig(RunSettings):
    models: tuple[str, ...]           # study models in plotting order
    bootstrap: BootstrapSettings
    hypotheses: HypothesisSettings
    colours: dict[str, str]           # one fixed colour per model (and for the label-shuffle curve under "shuffle")
