import numpy as np
import pandas as pd
import pytest

from common.io import atomic_path, create_array, read_array, read_parquet, write_parquet


def test_parquet_round_trip(tmp_path):
    table = pd.DataFrame({"image_id": ["a", "b"], "flags": [["x"], []], "label": [0, 1]})
    write_parquet(table, tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(read_parquet(tmp_path / "t.parquet"), table)


def test_interrupted_write_leaves_no_file(tmp_path):
    target = tmp_path / "out.txt"
    with pytest.raises(RuntimeError), atomic_path(target) as temporary:
        temporary.write_text("half")
        raise RuntimeError
    assert list(tmp_path.iterdir()) == []


def test_created_array_appears_only_when_finished_and_reads_back(tmp_path):
    target = tmp_path / "block.npy"
    with create_array(target, shape=(2, 3), dtype="float32") as array:
        array[:] = np.arange(6).reshape(2, 3)
        assert not target.exists()
    assert read_array(target).tolist() == [[0, 1, 2], [3, 4, 5]]
