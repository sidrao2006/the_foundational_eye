"""Bootstrap weights. The same test set always gets the same resamples, so every comparison between models is paired."""

import numpy as np
import torch
from torch import Tensor

from common.seeding import derived_rng


class Resampler:
    """Draws the resample weights of a test set once and keeps them, so all models, blocks and readouts share them."""

    def __init__(self, n_resamples: int, seed: int, device: torch.device):
        self.n_resamples, self.seed, self.device = n_resamples, seed, device
        self.cache: dict[tuple, tuple[np.ndarray, Tensor]] = {}

    def weights(self, key: tuple, positions: np.ndarray, strata: np.ndarray, subjects: np.ndarray | None) -> Tensor:
        """(1 + resamples, images): row 0 is the original sample (all ones); the other rows are bootstrap counts.

        key names the test set and level, positions its images (manifest rows, sorted). subjects=None resamples images
        within each stratum (class); otherwise subjects are resampled and bring all their images.
        """
        if key in self.cache:
            cached_positions, weights = self.cache[key]
            if not np.array_equal(cached_positions, positions):
                raise ValueError(f"test set {key} holds different images for different models; paired resampling needs equal sets")
            return weights
        generator = torch.Generator(self.device).manual_seed(int(derived_rng(self.seed, *map(str, key)).integers(2**62)))
        counts = self.subject_counts(subjects, generator) if subjects is not None else self.image_counts(strata, generator)
        weights = torch.cat([torch.ones(1, len(positions), device=self.device), counts])
        self.cache[key] = (positions, weights)
        return weights

    def image_counts(self, strata: np.ndarray, generator: torch.Generator) -> Tensor:
        counts = torch.zeros(self.n_resamples, len(strata), device=self.device)
        for stratum in np.unique(strata):
            members = torch.from_numpy(np.flatnonzero(strata == stratum)).to(self.device)
            drawn = torch.randint(len(members), (self.n_resamples, len(members)), generator=generator, device=self.device)
            counts.scatter_add_(1, members[drawn], torch.ones(drawn.shape, device=self.device))
        return counts

    def subject_counts(self, subjects: np.ndarray, generator: torch.Generator) -> Tensor:
        codes, inverse = np.unique(subjects, return_inverse=True)
        drawn = torch.randint(len(codes), (self.n_resamples, len(codes)), generator=generator, device=self.device)
        per_subject = torch.zeros(self.n_resamples, len(codes), device=self.device)
        per_subject.scatter_add_(1, drawn, torch.ones(drawn.shape, device=self.device))
        return per_subject[:, torch.from_numpy(inverse).to(self.device)]


def interval(values: Tensor, level: float) -> tuple[float, float]:
    """Percentile interval of the resamples (row 0, the original sample, excluded); NaN resamples are ignored."""
    resampled = values[1:].float().cpu().numpy()
    if np.isnan(resampled).all():
        return float("nan"), float("nan")
    tail = 100 * (1 - level) / 2
    low, high = np.nanpercentile(resampled, [tail, 100 - tail])
    return float(low), float(high)
