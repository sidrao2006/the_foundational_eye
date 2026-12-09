"""SHA-256 of the weights a model run used, to pin them, and the download of a weight file that is missing."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlretrieve

from probing.adapters.base import Adapter
from probing.config import ModelSpec

UNTRAINED = "untrained"

Fetcher = Callable[[str, Path], None]   # (url, where to write it)


def download(url: str, path: Path) -> None:
    """A Google Drive link goes through gdown (large files need its confirmation step); any other url through urllib."""
    if "drive.google.com" in url:
        import gdown

        gdown.download(url, str(path), quiet=False, use_cookies=False)
    else:
        urlretrieve(url, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_sha256(adapter: Adapter) -> str:
    """Hash of the weight file; for a model with no file (untrained control) a hash of its initial parameters."""
    if adapter.weight_file is not None:
        return file_sha256(adapter.weight_file)
    digest = hashlib.sha256()
    for name, tensor in adapter.model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.cpu().numpy().tobytes())
    return f"{UNTRAINED}:{digest.hexdigest()}"


def ensure_weight_file(spec: ModelSpec, fetch: Fetcher = download) -> None:
    """Download the weight file of a model that names a url and does not have it yet; an existing file is left to the pin check of the run.

    The download goes to a .part file and is renamed only once its hash matches the pin, so a bad download never looks complete.
    """
    if not spec.url or Path(spec.weights).exists():
        return
    if not spec.sha256:
        raise ValueError(f"{spec.weights} has a url but no sha256 pin in probing/config.yaml")
    path = Path(spec.weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    fetch(spec.url, partial)
    digest = file_sha256(partial)
    if digest != spec.sha256:
        partial.unlink()
        raise RuntimeError(f"{spec.url} has SHA-256 {digest}, expected {spec.sha256}")
    partial.replace(path)
