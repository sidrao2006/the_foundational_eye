"""Keep the Notre Dame segmenter weights outside the submodule: download what is missing by Google Drive file id, check every file against its SHA-256."""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pin:
    sha256: str
    drive_id: str                 # the file's id in the Notre Dame Google Drive folders named in their readmes


PINS = {
    "nestedsharedatrousresunet-006-0.028214-maskIoU-0.938446.pth": Pin(
        "76b0fb5f70390c70b72d30e90ecf5711f2d6624db4e885d15b142cdf98470965", "1InBg6kI2VF8tljg6k4of0sF1_uBnuOXN"),
    "resnet18-1543-0.047488-maskIoU-0.934494.pth": Pin(
        "aa333cbdd321785b10feedf41d9608d14d73fcf900b627b0611f08e69a1cad64", "1ofAnJ_JSsL7dLM8TR3a1n_Q0LM1AJHVc"),
    "resnet18-027-0.008222-maskIoU-0.967159.pth": Pin(
        "89fcd3879d78b44e3a6bb3baec40bf7ec902b249e6b794a88e3af8aa229e2815", "19ZI9QehiGsEjLabN7KTe2WQmf6qFI6hO"),
}

Fetcher = Callable[[str, Path], None]   # (Drive file id, where to write it)


def fetch_from_drive(drive_id: str, destination: Path) -> None:
    import gdown

    gdown.download(id=drive_id, output=str(destination), quiet=False, use_cookies=False)


def ensure_weights(directory: Path, names: tuple[str, ...], fetch: Fetcher = fetch_from_drive) -> None:
    """Every named file ends up in `directory` with its pinned hash, or the run stops."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        pin = PINS.get(name)
        if pin is None:
            raise ValueError(f"{name} has no pin in preprocess/weights.py")
        path = directory / name
        if path.exists():
            _verify(path, pin)
        else:
            _download(name, pin, path, fetch)


def _download(name: str, pin: Pin, path: Path, fetch: Fetcher) -> None:
    """Write to a .part file and rename only once the hash matches, so a bad download never looks complete."""
    LOGGER.info("downloading %s", name)
    partial = path.with_name(name + ".part")
    fetch(pin.drive_id, partial)
    try:
        _verify(partial, pin)
    except RuntimeError:
        partial.unlink()
        raise
    partial.replace(path)


def _verify(path: Path, pin: Pin) -> None:
    digest = sha256_of(path)
    if digest != pin.sha256:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {pin.sha256}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
