import torch

from common.seeding import derived_rng, seed_everything


def test_derived_rng_is_reproducible_and_differs_by_key():
    assert derived_rng(0, "p1", 2).integers(1 << 30) == derived_rng(0, "p1", 2).integers(1 << 30)
    assert derived_rng(0, "p1").integers(1 << 30) != derived_rng(0, "p2").integers(1 << 30)


def test_seed_everything_makes_torch_reproducible():
    seed_everything(7)
    first = torch.rand(3)
    seed_everything(7)
    assert torch.equal(first, torch.rand(3))
