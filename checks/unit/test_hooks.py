import numpy as np
import pytest
from PIL import Image

from checks import hooks
from checks.config import ChecksConfig, HookSettings, QcSettings, ResourceSettings, SmokeSettings
from probing.adapters.registry import build_adapter
from probing.config import ModelSpec

SPEC = ModelSpec(adapter="timm_vit", arch="vit_tiny_patch16_224", random_init_seed=0)


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    files = []
    for i in range(3):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (224, 224), dtype=np.uint8)).save(path)
        files.append(path)
    config = ChecksConfig("t", tmp_path, 0, ("hooks",), HookSettings(("tiny",), 2, 3, 1e-6, 1e-5), ResourceSettings((), 0.85),
                          SmokeSettings("tiny", 3, 1), QcSettings(4, 2, 32, 2))
    return files, config


def failed_checks(records) -> set[str]:
    return {record["check"] for record in records if not record["passed"]}


def test_hooks_pass_for_a_correct_adapter_except_the_unset_weight_pin(setup):
    files, config = setup
    assert failed_checks(hooks.hook_records(SPEC, files, config)) == {"2"}


def test_hooks_catch_a_block_numbering_error_and_a_wrong_input_mean(setup, monkeypatch):
    files, config = setup

    def broken_adapter(spec):
        adapter = build_adapter(spec)
        adapter.mean = (0.5, 0.5, 0.5)                                     # not what the library normalises with
        correct_block = adapter.block
        adapter.block = lambda i, tokens: correct_block(min(i + 1, adapter.n_blocks), tokens)   # off by one
        return adapter

    monkeypatch.setattr(hooks, "build_adapter", broken_adapter)
    assert {"1a", "1c", "1f"} <= failed_checks(hooks.hook_records(SPEC, files, config))
