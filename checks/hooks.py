"""Check step `hooks`: prove that the rolling engine computes what each model's own library computes.

Runs on a sanity batch of included images, stratified by dataset and class with a fixed seed, with TF32 off.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from checks import reference
from checks.config import ChecksConfig
from checks.report import result
from common.config import REPO_ROOT, load_config
from common.io import read_array, read_parquet
from common.paths import MAIN_CROP_FACTOR, RunPaths, require
from common.tables import included_images
from probing.adapters.open_clip_vit import OpenClipViT
from probing.adapters.registry import build_adapter
from probing.buffer import block_path, write_block
from probing.config import ModelSpec, ProbingConfig
from probing.loader import crop_batches
from probing.run_model import crop_files
from probing.weights import weights_sha256


HOOK_CHECKS = {
    "1a": "input normalisation equals the library's", "1b": "token count equals the library's",
    "1c": "every block's CLS and patch outputs equal the library's", "1d": "token embedding equals the library's first-block input",
    "1e": "final embedding equals the official output", "1f": "attention and MLP branches rebuild every block output",
    "1g": "no dropout or other stochastic module is active", "1h": "quick-GELU setting matches the pretrained tag",
    "2": "weights hash equals the pin in probing/config.yaml", "3": "blocks stored on disk equal one unbroken forward pass",
}
RESUME_CHECK = "stopped and resumed run equals an uninterrupted one"


def check_hooks(config: ChecksConfig, paths: RunPaths) -> list[dict]:
    """Hook checks 1a to 3 for every model in checks/config.yaml, each summarised over blocks (worst value, all passed)."""
    require(paths.manifest)
    probing = load_config(REPO_ROOT / "probing" / "config.yaml", ProbingConfig)
    batch = sanity_batch(paths, config.hooks.sanity_images, config.seed)
    files = crop_files(paths.crops(MAIN_CROP_FACTOR), batch)
    return [summary for key in config.hooks.models for summary in summarised(key, hook_records(probing.models[key], files, config))]


def summarised(model: str, records: list[dict]) -> list[dict]:
    table = pd.DataFrame(records)
    results = []
    for (check, statistic), part in table.groupby(["check", "statistic"], sort=False):
        name = RESUME_CHECK if statistic == "resumed_run_identical" else HOOK_CHECKS[check]
        worst = part.value.max()
        value = f"worst difference {worst:.1e} (limit {part.tolerance.iloc[0]:g})" if statistic.startswith("max_abs_diff") else bool(part.passed.all())
        results.append(result(f"{model}: {name}", value, bool(part.passed.all()), " ".join(part.detail.unique()).strip()))
    return results


def sanity_batch(paths: RunPaths, size: int, seed: int) -> pd.DataFrame:
    """size included images spread evenly over dataset x class cells, chosen with a fixed seed."""
    images = included_images(read_parquet(paths.manifest))
    rng = np.random.default_rng(seed)
    cells = [part.iloc[rng.permutation(len(part))] for _, part in images.groupby(["dataset", "label"])]
    picked = pd.concat([part.iloc[turn:turn + 1] for turn in range(max(map(len, cells))) for part in cells])
    return picked.head(size)[["image_id", "dataset", "label"]].reset_index(drop=True)


def hook_records(spec: ModelSpec, files: list[Path], config: ChecksConfig) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_adapter(spec).to(device)
    tolerance, records = config.hooks.tolerance, []

    def record(check: str, block: int, statistic: str, value: float, limit: float | None, passed: bool, detail: str = "") -> None:
        records.append({"check": check, "block": block, "statistic": statistic, "value": float(value),
                        "tolerance": limit, "passed": bool(passed), "detail": detail})

    worst: dict[tuple[str, int], float] = {}
    track = lambda check, block, value: worst.__setitem__((check, block), max(worst.get((check, block), 0.0), float(value)))
    normalisation = reference.library_normalisation(adapter, spec)
    for pixels in crop_batches(files, config.hooks.batch, 0):
        pixels = pixels.to(device)
        x = adapter.normalise(pixels)
        with torch.inference_mode():
            track("1a", 0, (x - library_input(pixels, normalisation)).abs().max())
            tokens = adapter.embed(x)
            library = reference.intermediates(adapter, x)
            track("1b", 0, abs(tokens.shape[1] - adapter.n_prefix - library[0][1].shape[1]))
            track("1d", 0, (tokens - reference.first_block_input(adapter, x)).abs().max())
            for i in range(1, adapter.n_blocks + 1):
                before = tokens
                tokens = adapter.block(i, before)
                normed = adapter.final_norm(tokens)
                cls, patches = library[i - 1]
                track("1c", i, torch.maximum((normed[:, 0] - cls).abs().max(), (normed[:, adapter.n_prefix:] - patches).abs().max()))
                rebuilt = reference.after_mlp_branch(adapter, i, adapter.block_post_attn(i, before))
                track("1f", i, (rebuilt - tokens).abs().max())
            if adapter.has_embedding:
                track("1e", adapter.n_blocks, (reference.assembled_embedding(adapter, tokens) - reference.official_output(adapter, x)).abs().max())
                track("1e", adapter.n_blocks + 1, (adapter.embedding(x) - reference.official_output(adapter, x)).abs().max())
            else:
                track("1e", adapter.n_blocks, (adapter.final_norm(tokens)[:, 0] - reference.official_output(adapter, x)).abs().max())
    limits = {"1a": config.hooks.input_tolerance, "1b": 0.0}
    for (check, block), value in sorted(worst.items()):
        limit = limits.get(check, tolerance)
        record(check, block, "max_abs_diff", value, limit, value <= limit)
    record("1g", -1, "all_eval", reference.stochastic_modules_inactive(adapter), None, reference.stochastic_modules_inactive(adapter))
    if isinstance(adapter, OpenClipViT):
        matches = reference.activation_matches_pretrained_tag(adapter, spec)
        record("1h", -1, "activation_matches_tag", matches, None, matches)
    digest = weights_sha256(adapter)
    record("2", -1, "pin_equal", digest == spec.sha256, None, bool(spec.sha256) and digest == spec.sha256,
           detail=f"sha256 {digest}; paste into probing/config.yaml" if digest != spec.sha256 else "")
    records.extend(rolling_records(adapter, files, config, device, tolerance))
    return records


def library_input(pixels: torch.Tensor, normalisation: transforms.Normalize) -> torch.Tensor:
    """The library's own normalisation of the same greyscale crops, from 8-bit pixel values as an RGB image."""
    grey = (pixels * 255).round().to(torch.uint8).cpu().numpy()
    batch = torch.stack([transforms.ToTensor()(Image.fromarray(image).convert("RGB")) for image in grey])
    return normalisation(batch).to(pixels.device)


def rolling_records(adapter, files: list[Path], config: ChecksConfig, device: torch.device, tolerance: float) -> list[dict]:
    """The real rolling engine on the sanity batch, in a temporary folder, against one unbroken forward pass; then stop and resume."""
    n, size, rows = len(files), config.hooks.batch, []
    with tempfile.TemporaryDirectory() as folder:
        whole, interrupted = Path(folder) / "whole", Path(folder) / "interrupted"
        build_blocks(adapter, files, whole, range(adapter.n_blocks + 1), size, device)
        for start, pixels in zip(range(0, n, size), crop_batches(files, size, 0)):
            with torch.inference_mode():
                tokens = adapter.embed(adapter.normalise(pixels.to(device)))
                for i in range(adapter.n_blocks + 1):
                    if i > 0:
                        tokens = adapter.block(i, tokens)
                    stored = torch.from_numpy(np.array(read_array(block_path(whole, i))[start:start + len(tokens)])).to(device)
                    rows.append((i, float((stored - tokens).abs().max())))
        half = adapter.n_blocks // 2
        build_blocks(adapter, files, interrupted, range(half + 1), size, device)
        for old in range(half):
            block_path(interrupted, old).unlink(missing_ok=True)       # what the real run leaves after stopping
        build_blocks(adapter, files, interrupted, range(half + 1, adapter.n_blocks + 1), size, device)
        same = np.array_equal(read_array(block_path(whole, adapter.n_blocks)), read_array(block_path(interrupted, adapter.n_blocks)))
    worst: dict[int, float] = {}
    for block, value in rows:
        worst[block] = max(worst.get(block, 0.0), value)
    records = [{"check": "3", "block": block, "statistic": "max_abs_diff_vs_unbroken", "value": value, "tolerance": tolerance,
                "passed": value <= tolerance, "detail": ""} for block, value in worst.items()]
    records.append({"check": "3", "block": adapter.n_blocks, "statistic": "resumed_run_identical", "value": float(same),
                    "tolerance": None, "passed": bool(same), "detail": ""})
    return records


def build_blocks(adapter, files: list[Path], features: Path, blocks: range, size: int, device: torch.device) -> None:
    for block in blocks:
        crops = crop_batches(files, size, 0) if block == 0 else None
        write_block(adapter, block, features, crops, len(files), size, device)
