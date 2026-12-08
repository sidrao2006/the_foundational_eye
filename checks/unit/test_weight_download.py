import hashlib

import pytest

from probing.config import ModelSpec
from probing.weights import ensure_weight_file

CONTENT = b"weights"
PIN = hashlib.sha256(CONTENT).hexdigest()


class Server:
    """Stands in for the download: writes `content` where asked and records the urls requested."""

    def __init__(self, content=CONTENT):
        self.content, self.urls = content, []

    def __call__(self, url, destination):
        self.urls.append(url)
        destination.write_bytes(self.content)


def spec(path, sha256=PIN):
    return ModelSpec(adapter="timm_vit", weights=str(path), url="https://example.org/w.pth", sha256=sha256)


def test_a_missing_file_is_downloaded_into_a_new_folder_and_no_partial_file_is_left(tmp_path):
    server = Server()
    ensure_weight_file(spec(tmp_path / "new" / "w.pth"), server)
    assert server.urls == ["https://example.org/w.pth"]
    assert [path.name for path in (tmp_path / "new").iterdir()] == ["w.pth"]


def test_an_existing_file_is_not_downloaded_again(tmp_path):
    (tmp_path / "w.pth").write_bytes(b"anything")
    server = Server()
    ensure_weight_file(spec(tmp_path / "w.pth"), server)
    assert server.urls == []


def test_a_corrupt_download_is_rejected_and_removed(tmp_path):
    with pytest.raises(RuntimeError, match="expected"):
        ensure_weight_file(spec(tmp_path / "w.pth"), Server(b"corrupt"))
    assert list(tmp_path.iterdir()) == []


def test_a_url_without_a_pin_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no sha256"):
        ensure_weight_file(spec(tmp_path / "w.pth", sha256=""), Server())
