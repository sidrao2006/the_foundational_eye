import hashlib

import pytest

from preprocess.weights import PINS, Pin, ensure_weights

CONTENT = b"weights"


@pytest.fixture(autouse=True)
def toy_pin(monkeypatch):
    monkeypatch.setitem(PINS, "toy.pth", Pin(hashlib.sha256(CONTENT).hexdigest(), "folder"))


class Drive:
    """Stands in for Google Drive: writes `content` where asked and records what was requested."""

    def __init__(self, content=CONTENT):
        self.content, self.requests = content, []

    def __call__(self, folder, name, destination):
        self.requests.append((folder, name))
        destination.write_bytes(self.content)


def test_a_file_with_the_right_hash_is_not_downloaded(tmp_path):
    (tmp_path / "toy.pth").write_bytes(CONTENT)
    drive = Drive()
    ensure_weights(tmp_path, ("toy.pth",), drive)
    assert drive.requests == []


def test_a_missing_file_is_downloaded_into_a_new_folder_and_no_partial_file_is_left(tmp_path):
    drive = Drive()
    ensure_weights(tmp_path / "new" / "weights", ("toy.pth",), drive)
    assert drive.requests == [("folder", "toy.pth")]
    assert [path.name for path in (tmp_path / "new" / "weights").iterdir()] == ["toy.pth"]


def test_a_corrupt_download_is_rejected_and_removed(tmp_path):
    with pytest.raises(RuntimeError, match="expected"):
        ensure_weights(tmp_path, ("toy.pth",), Drive(b"corrupt"))
    assert list(tmp_path.iterdir()) == []


def test_an_existing_file_with_the_wrong_hash_stops_the_run_and_is_kept(tmp_path):
    (tmp_path / "toy.pth").write_bytes(b"other")
    drive = Drive()
    with pytest.raises(RuntimeError, match="expected"):
        ensure_weights(tmp_path, ("toy.pth",), drive)
    assert (tmp_path / "toy.pth").read_bytes() == b"other" and drive.requests == []


def test_a_file_without_a_pin_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no pin"):
        ensure_weights(tmp_path, ("unknown.pth",), Drive())
