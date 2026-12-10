import pandas as pd

from probing.config import SplitSettings
from probing.splits import build_splits

SETTINGS = SplitSettings(p1_folds=3, p2_bona_fide_test_share=0.5, mlp_val_share=0.25)


def synthetic_images() -> pd.DataFrame:
    """Two datasets. 'a' (sensor S1): 8 bona fide subjects and 4 print subjects; 'b' (sensor S2): 4 bona fide, 4 lens."""
    rows = []
    for dataset, sensor, pai, count, first in (("a", "S1", "bona_fide", 8, 0), ("a", "S1", "print", 4, 100),
                                               ("b", "S2", "bona_fide", 4, 200), ("b", "S2", "lens", 4, 300)):
        for subject in range(first, first + count):
            for image in range(2):
                rows.append((f"{dataset}{subject}_{pai}_{image}", dataset, sensor, f"{dataset}:{subject}", pai,
                             int(pai != "bona_fide")))
    return pd.DataFrame(rows, columns=["image_id", "dataset", "sensor", "subject", "pai", "label"])


def sides(splits: pd.DataFrame, images: pd.DataFrame, protocol: str, split_id: str):
    part = splits[(splits.protocol == protocol) & (splits.split_id == split_id)].merge(images, on="image_id")
    return part, set(part.subject[part.role == "test"]), set(part.subject[part.role.isin(["train", "val"])])


def test_no_subject_on_both_sides_and_p1_tests_every_image_once():
    images = synthetic_images()
    splits, skipped = build_splits(images, SETTINGS, seed=0)
    assert skipped == []
    for protocol, split_id in splits[["protocol", "split_id"]].drop_duplicates().itertuples(index=False):
        _, test, train = sides(splits, images, protocol, split_id)
        assert not test & train
    p1_tests = splits[(splits.protocol == "P1") & (splits.role == "test")]
    assert sorted(p1_tests.image_id) == sorted(images.image_id)


def test_p2_tests_bona_fide_only_from_the_held_out_attack_sensors():
    images = synthetic_images()
    splits, _ = build_splits(images, SETTINGS, seed=0)
    part, _, _ = sides(splits, images, "P2", "lens")
    test = part[part.role == "test"]
    assert set(test.pai) == {"lens", "bona_fide"} and set(test.sensor) == {"S2"}
    assert (test.label == 0).sum() == 2 * 2  # half of the 4 sensor-S2 bona fide subjects, 2 images each
    assert "lens" not in set(part.pai[part.role.isin(["train", "val"])])


def test_p3_holds_one_dataset_out_and_shuffles_keep_class_counts():
    images = synthetic_images()
    splits, _ = build_splits(images, SETTINGS, seed=0)
    part, _, _ = sides(splits, images, "P3", "b")
    assert set(part.dataset[part.role == "test"]) == {"b"} and set(part.dataset[part.role == "train"]) == {"a"}
    trained = part[part.role.isin(["train", "val"])]
    assert sorted(trained.shuffle_pad.value_counts().tolist()) == sorted(trained.label.value_counts().tolist())
    assert part.shuffle_pad[part.role == "test"].isna().all()
    assert (trained.groupby("subject").shuffle_pad.nunique() == 1).all()


def test_splits_check_passes_on_good_splits_and_fails_when_a_subject_crosses_sides(tmp_path):
    from checks.report import all_passed
    from checks.split_checks import check_splits
    from common.io import write_parquet
    from common.paths import RunPaths

    images = synthetic_images().assign(duplicate_of=None, decode_status="ok", seg_status="ok")
    paths = RunPaths.of(tmp_path, "t")
    write_parquet(images, paths.manifest)
    splits, _ = build_splits(images, SETTINGS, seed=0)
    write_parquet(splits, paths.splits)
    assert all_passed({"splits": check_splits(None, paths)})
    crossing = splits[(splits.protocol == "P3") & (splits.split_id == "b")].copy()
    one_image_of_a_training_subject = images.image_id[images.dataset == "a"].iloc[0]
    crossing.loc[crossing.image_id == one_image_of_a_training_subject, "role"] = "test"
    write_parquet(pd.concat([splits[~((splits.protocol == "P3") & (splits.split_id == "b"))], crossing]), paths.splits)
    assert not all_passed({"splits": check_splits(None, paths)})
