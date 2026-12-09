import dataclasses
import logging
import shutil

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from common.io import read_json, read_parquet, write_parquet
from common.paths import RunPaths
from probing.config import (CropAblationSettings, ExtractionSettings, LogregSettings, MlpSettings, ModelSpec,
                            PostAttentionSettings, ProbeFreeSettings, ProbingConfig, SplitSettings)
from probing import run_model as run_model_module
from probing.run_model import load_problem, main_run, run_model
from probing.splits import build_splits


def tiny_config(tmp_path) -> ProbingConfig:
    spec = ModelSpec(adapter="timm_vit", arch="vit_tiny_patch16_224", random_init_seed=0)
    return ProbingConfig(
        run_name="t", runs_root=tmp_path, seed=0, steps=("models",), models={"tiny": spec},
        splits=SplitSettings(2, 0.5, 0.25), extraction=ExtractionSettings(batch_size=8, loader_workers=0),
        logreg=LogregSettings(c_grid=(0.01, 1.0), max_iter=20, history=5, tol_grad=1e-6, chunk_rows=16),
        mlp=MlpSettings(hidden=4, lr=0.01, batch=8, max_epochs=2, plateau_patience=2, plateau_factor=0.1, seeds=(0, 1),
                        all_patch_depths=(0.5,)),
        probe_free=ProbeFreeSettings(knn_k=3), crop_ablation=CropAblationSettings((), ()), post_attention=PostAttentionSettings(None))


def tiny_run(tmp_path):
    """24 images: datasets a and b, sensors S1 and S2, bona fide and attacks, 12 subjects with two images each."""
    rng = np.random.default_rng(0)
    rows = []
    for subject in range(12):
        dataset, sensor = ("a", "S1") if subject < 6 else ("b", "S2")
        pai = "bona_fide" if subject % 2 == 0 else ("print" if dataset == "a" else "lens")
        for image in range(2):
            rows.append({"image_id": f"{dataset}__{subject}{image}", "dataset": dataset, "sensor": sensor,
                         "subject": f"{dataset}:{subject}", "pai": pai, "label": int(pai != "bona_fide"),
                         "single_sensor_cell": f"{dataset}/{sensor}", "duplicate_of": None, "decode_status": "ok",
                         "seg_status": "ok"})
    manifest = pd.DataFrame(rows)
    paths = RunPaths.of(tmp_path, "t")
    write_parquet(manifest, paths.manifest)
    for row in rows:
        path = paths.crops(1.25) / row["dataset"] / f"{row['image_id']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (224, 224), dtype=np.uint8)).save(path)
    splits, _ = build_splits(manifest, SplitSettings(2, 0.5, 0.25), 0)
    write_parquet(splits, paths.splits)
    return paths


def test_run_model_writes_every_table_and_deletes_buffers(tmp_path):
    config, logger = tiny_config(tmp_path), logging.getLogger("t")
    paths = tiny_run(tmp_path)
    problem = load_problem(paths)
    run = main_run(paths, "tiny", 1.25)
    run_model("tiny", config.models["tiny"], run, problem, config, logger)
    assert read_json(run.results / "state.json")["last_done_block"] == 12 and not list((run.features / "buffer").glob("*.npy"))
    scores = read_parquet(run.results / "block_12" / "scores.parquet")
    assert {"logreg", "mlp", "knn"} <= set(scores.probe) and {"pad", "sensor", "dataset"} <= set(scores.task)
    assert set(scores.control) == {"real", "shuffle"} and (scores.subset == "single_sensor").any()
    p1 = scores[(scores.protocol == "P1") & (scores.subset == "all") & (scores.probe == "logreg") & (scores.task == "pad")
                & (scores.readout == "cls") & (scores.control == "real")]
    assert sorted(p1.image_id.astype(str)) == sorted(problem.images.image_id)      # every image tested exactly once
    assert (run.features / "cls.npy").exists() and read_parquet(run.results / "tuning.parquet").block.nunique() == 13


def test_a_run_stopped_after_block_six_and_resumed_equals_an_uninterrupted_run(tmp_path, monkeypatch):
    config, logger = tiny_config(tmp_path), logging.getLogger("t")
    uninterrupted_paths = tiny_run(tmp_path)
    interrupted_paths = RunPaths.of(tmp_path, "u")
    shutil.copytree(uninterrupted_paths.root, interrupted_paths.root)
    problem = load_problem(uninterrupted_paths)
    run_model("tiny", config.models["tiny"], main_run(uninterrupted_paths, "tiny", 1.25), problem, config, logger)

    real_jobs, stopped = run_model_module.run_jobs, main_run(interrupted_paths, "tiny", 1.25)

    def stop_at_seven(block, *args, **kwargs):
        if block == 7:
            raise KeyboardInterrupt
        return real_jobs(block, *args, **kwargs)

    monkeypatch.setattr(run_model_module, "run_jobs", stop_at_seven)
    with pytest.raises(KeyboardInterrupt):
        run_model("tiny", config.models["tiny"], stopped, problem, config, logger)
    assert read_json(stopped.results / "state.json")["last_done_block"] == 6 and (stopped.features / "buffer" / "block_6.npy").exists()
    monkeypatch.setattr(run_model_module, "run_jobs", real_jobs)
    run_model("tiny", config.models["tiny"], stopped, problem, config, logger)
    for block in (6, 12):
        expected = read_parquet(uninterrupted_paths.results("tiny") / f"block_{block}" / "scores.parquet")
        actual = read_parquet(stopped.results / f"block_{block}" / "scores.parquet")
        pd.testing.assert_frame_equal(expected, actual)


def test_post_attention_run_probes_blocks_one_to_last_and_reads_other_tokens_than_the_block_output(tmp_path):
    from probing.run_model import ModelRun
    config, logger, paths = tiny_config(tmp_path), logging.getLogger("t"), tiny_run(tmp_path)
    problem = load_problem(paths)
    main = main_run(paths, "tiny", 1.25)
    run_model("tiny", config.models["tiny"], main, problem, config, logger)
    run = ModelRun(paths.crops(1.25), paths.post_attention("tiny") / "features", paths.post_attention("tiny") / "results",
                   ("cls", "mean"), embedding=False, post_attention=True)
    run_model("tiny", config.models["tiny"], run, problem, config, logger)
    blocks = sorted(int(p.name.split("_")[1]) for p in run.results.glob("block_*"))
    assert blocks == list(range(1, 13)) and not list((run.features / "buffer").glob("*.npy"))
    after_attention, output = np.load(run.features / "cls.npy", mmap_mode="r"), np.load(main.features / "cls.npy", mmap_mode="r")
    assert not np.allclose(after_attention[3], output[3]) and np.allclose(after_attention[12] != 0, True)
    scores = read_parquet(run.results / "block_3" / "scores.parquet")
    assert set(scores.readout) == {"cls", "mean"}


def test_a_changed_probe_setting_or_split_refuses_to_continue_an_old_run(tmp_path):
    config, logger = tiny_config(tmp_path), logging.getLogger("t")
    paths = tiny_run(tmp_path)
    problem, run = load_problem(paths), main_run(paths, "tiny", 1.25)
    run_model("tiny", config.models["tiny"], run, problem, config, logger)
    changed_seed = dataclasses.replace(config, seed=config.seed + 1)
    with pytest.raises(ValueError, match="remove it to start over"):
        run_model("tiny", config.models["tiny"], run, problem, changed_seed, logger)
    other_split = dataclasses.replace(problem, splits=[dataclasses.replace(problem.splits[0], test=problem.splits[0].test[:-1])] + problem.splits[1:])
    with pytest.raises(ValueError, match="remove it to start over"):
        run_model("tiny", config.models["tiny"], run, other_split, config, logger)


def test_knn_skips_splits_with_fewer_training_rows_than_k(tmp_path):
    config, paths = tiny_config(tmp_path), tiny_run(tmp_path)
    config = dataclasses.replace(config, probe_free=ProbeFreeSettings(knn_k=1000))
    run = main_run(paths, "tiny", 1.25)
    run_model("tiny", config.models["tiny"], run, load_problem(paths), config, logging.getLogger("t"))
    scores = read_parquet(run.results / "block_12" / "scores.parquet")
    assert "knn" not in set(scores.probe) and "logreg" in set(scores.probe)
