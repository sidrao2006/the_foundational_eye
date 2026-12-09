"""SHA-256 of the weights a model run used, to pin them."""

import hashlib
from pathlib import Path

from probing.adapters.base import Adapter

UNTRAINED = "untrained"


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
