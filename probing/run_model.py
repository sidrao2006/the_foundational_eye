"""One rolling pass of one model: every block is computed once, probed, and its predecessor deleted."""

import hashlib
import json
import logging
import time
from functools import partial
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.config import config_to_dict
from common.io import read_json, read_parquet, write_array, write_json, write_parquet
from common.logging import labelled
from common.paths import RunPaths, require
from common.tables import included_images
from probing.adapters.base import Adapter
from probing.adapters.registry import build_adapter
from probing.buffer import block_path, write_block
from probing.config import ModelSpec, ProbingConfig
from probing.features import Readouts, store_pool
from probing.jobs import Problem, run_jobs
from probing.loader import crop_batches
from probing.rows import class_numbers, split_rows
from probing.weights import weights_sha256

EMBEDDING_BLOCK = -1


@dataclass(frozen=True)
class ModelRun:
    """Where one rolling pass reads and writes, and which readouts it probes."""
    crops: Path                   # crops/<factor>
    features: Path
    results: Path
    readouts: tuple[str, ...]
    embedding: bool = True        # also probe the model's projected embedding, when it has one
    post_attention: bool = False  # probe each block's tokens after its attention branch instead of its output (blocks 1 ... L)


def main_run(paths: RunPaths, model: str, factor: float) -> ModelRun:
    return ModelRun(paths.crops(factor), paths.features(model), paths.results(model), ("cls", "mean", "patches"))


def load_problem(paths: RunPaths) -> Problem:
    """Included images in manifest order, with the splits and task labels as row numbers into that order."""
    require(paths.manifest, paths.splits)
    images = included_images(read_parquet(paths.manifest)).reset_index(drop=True)
    cells = {cell: np.flatnonzero((images.single_sensor_cell == cell).to_numpy())
             for cell in sorted(images.single_sensor_cell.dropna().unique())}
    return Problem(images, split_rows(read_parquet(paths.splits), pd.Index(images.image_id)), class_numbers(images), cells)


def crop_files(crops: Path, images: pd.DataFrame) -> list[Path]:
    return [crops / dataset / f"{image_id}.png" for dataset, image_id in zip(images.dataset, images.image_id)]


def run_model(key: str, spec: ModelSpec, run: ModelRun, problem: Problem, config: ProbingConfig,
              logger: logging.Logger) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_adapter(spec).to(device)
    digest = check_weights(key, spec, adapter, logger)
    image_ids, n_images = pd.Index(problem.images.image_id), len(problem.images)
    prepare_features(run, adapter, image_ids)
    state = load_state(run, digest, n_images, run_fingerprint(problem, config))
    files = crop_files(run.crops, problem.images)
    depths = {round(depth * adapter.n_blocks) for depth in config.mlp.all_patch_depths}
    logger = labelled(logger, key)
    logger.info("%d blocks; readouts %s; MLP on CLS and mean-patch at every block%s", adapter.n_blocks, ", ".join(run.readouts),
                f", on all-patch at blocks {', '.join(map(str, sorted(depths)))}" if "patches" in run.readouts else "")
    for block in range(state["last_done_block"] + 1, adapter.n_blocks + 1):
        began = time.perf_counter()
        crops = crop_batches(files, config.extraction.batch_size, config.extraction.loader_workers) if block == 0 else None
        batch_size, keep = config.extraction.batch_size, block < adapter.n_blocks      # no block follows the last
        if run.post_attention and block == 0:                  # block 0 has no attention branch to read
            write_block(adapter, block, run.features, crops, n_images, batch_size, device)
            state["last_done_block"] = block
            write_json(state, run.results / "state.json")
            continue
        readouts = Readouts.empty(adapter, n_images, device, "patches" in run.readouts)
        sink = partial(readouts.add, adapter)
        if run.post_attention:
            write_block(adapter, block, run.features, crops, n_images, batch_size, device, store=keep)
            write_block(adapter, block, run.features, None, n_images, batch_size, device, after_attention=True, store=False, sink=sink)
        else:
            write_block(adapter, block, run.features, crops, n_images, batch_size, device, store=keep, sink=sink)
        store_pool(readouts, block, run.features)
        probed = {name: readouts.get(name) for name in run.readouts}
        mlp_names = tuple(name for name in probed if name != "patches" or block in depths)
        save_block(run, block, run_jobs(block, probed, mlp_names, problem, config, device, logger, image_ids))
        state["last_done_block"] = block
        write_json(state, run.results / "state.json")
        if block > 0:
            block_path(run.features, block - 1).unlink(missing_ok=True)
        del readouts, probed                                   # free the all-patch matrix before the next block allocates its own
        logger.info("block %d/%d done in %.0f s", block, adapter.n_blocks, time.perf_counter() - began)
    if run.embedding and not state["embedding_done"] and adapter.has_embedding:
        run_embedding_point(adapter, run, problem, config, device, logger, files, image_ids)
    state["embedding_done"] = True
    write_json(state, run.results / "state.json")
    block_path(run.features, adapter.n_blocks).unlink(missing_ok=True)


def check_weights(key: str, spec: ModelSpec, adapter: Adapter, logger: logging.Logger) -> str:
    digest = weights_sha256(adapter)
    if spec.sha256 and spec.sha256 != digest:
        raise ValueError(f"{key}: weights hash {digest} differs from the pin {spec.sha256}")
    if not spec.sha256:
        logger.warning("%s: no weights pin in probing/config.yaml; hash is %s", key, digest)
    return digest


def prepare_features(run: ModelRun, adapter: Adapter, image_ids: pd.Index) -> None:
    """Write the row order of this model's feature files, and create the permanent pooled arrays."""
    index = run.features / "index.parquet"
    if index.exists():
        if not read_parquet(index).image_id.equals(pd.Series(image_ids, name="image_id")):
            raise ValueError(f"{index} holds a different image order than the manifest gives now")
    else:
        write_parquet(pd.DataFrame({"image_id": image_ids}), index)
    for name in ("cls", "mean"):
        path = run.features / f"{name}.npy"
        if not path.exists():
            np.lib.format.open_memmap(path, mode="w+", dtype="float16",
                                      shape=(adapter.n_blocks + 1, len(image_ids), adapter.width)).flush()


def run_fingerprint(problem: Problem, config: ProbingConfig) -> str:
    """What besides the weights decides a block's scores: probe settings, seed, images, splits and labels."""
    digest = hashlib.sha256()
    settings = {name: config_to_dict(getattr(config, name)) for name in ("logreg", "mlp")}
    digest.update(json.dumps([settings, config.seed], sort_keys=True).encode())
    digest.update("\n".join(problem.images.image_id.astype(str)).encode())
    for split in problem.splits:
        digest.update(f"{split.protocol}/{split.split_id}".encode())
        for rows in (split.train, split.fit, split.val, split.test, *(split.shuffle[task] for task in sorted(split.shuffle))):
            digest.update(np.ascontiguousarray(rows, dtype=np.int64).tobytes())
    for task in sorted(problem.codes):
        digest.update(np.ascontiguousarray(problem.codes[task], dtype=np.int64).tobytes())
    return digest.hexdigest()


def load_state(run: ModelRun, digest: str, n_images: int, fingerprint: str) -> dict:
    """Where a stopped run resumes; a run on other weights, images, splits or probe settings must not continue an old one."""
    file = run.results / "state.json"
    if not file.exists():
        return {"last_done_block": -1, "weights_sha256": digest, "n_images": n_images, "run_sha256": fingerprint, "embedding_done": False}
    state = read_json(file)
    if (state["weights_sha256"], state["n_images"], state.get("run_sha256")) != (digest, n_images, fingerprint):
        raise ValueError(f"{file} belongs to other weights, images, splits or probe settings; remove it to start over")
    return state


def save_block(run: ModelRun, block: int, result) -> None:
    folder = run.results / f"block_{block}"
    write_parquet(result.scores.frame(), folder / "scores.parquet")
    write_parquet(pd.DataFrame(result.fits), folder / "fits.parquet")
    tuning = pd.concat(result.tuning, ignore_index=True)
    file = run.results / "tuning.parquet"
    if file.exists():
        earlier = read_parquet(file)
        tuning = pd.concat([earlier[earlier.block != block], tuning], ignore_index=True)
    write_parquet(tuning, file)


def run_embedding_point(adapter: Adapter, run: ModelRun, problem: Problem, config: ProbingConfig,
                        device: torch.device, logger: logging.Logger, files: list[Path], image_ids: pd.Index) -> None:
    """The model's projected embedding, probed like a CLS readout under block = -1."""
    parts = []
    for pixels in crop_batches(files, config.extraction.batch_size, config.extraction.loader_workers):
        with torch.inference_mode():
            parts.append(adapter.embedding(adapter.normalise(pixels.to(device))).cpu())
    embedding = torch.cat(parts)
    write_array(embedding.numpy(), run.features / "embed.npy")
    result = run_jobs(EMBEDDING_BLOCK, {"embed": embedding.half().to(device)}, ("embed",), problem, config, device, logger, image_ids)
    save_block(run, EMBEDDING_BLOCK, result)
    logger.info("block -1 (projected embedding) done")
