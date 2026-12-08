"""Keep the Notre Dame segmenter weights outside the submodule: download what is missing, check every file against its SHA-256."""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

HDBIF_FOLDER = "1GU3jccid9ljghZrV5CvcLY4xuhWSaEsM"       # Google Drive folders named in the Notre Dame readmes
ARCIRIS_FOLDER = "1TrDiqw5-JyIIP9pEwB742yNwjg-IeN3j"
BSIF_FILTER = "ICAtextureFilters_17x17_5bit.pt"         # the Notre Dame code loads it at start-up; the study never uses it


@dataclass(frozen=True)
class Pin:
    sha256: str
    drive_folder: str


PINS = {
    "nestedsharedatrousresunet-006-0.028214-maskIoU-0.938446.pth": Pin(
        "76b0fb5f70390c70b72d30e90ecf5711f2d6624db4e885d15b142cdf98470965", HDBIF_FOLDER),
    "resnet18-1543-0.047488-maskIoU-0.934494.pth": Pin(
        "aa333cbdd321785b10feedf41d9608d14d73fcf900b627b0611f08e69a1cad64", ARCIRIS_FOLDER),
    "resnet18-027-0.008222-maskIoU-0.967159.pth": Pin(
        "89fcd3879d78b44e3a6bb3baec40bf7ec902b249e6b794a88e3af8aa229e2815", HDBIF_FOLDER),
    BSIF_FILTER: Pin(
        "1d61b594905e38bacb6d2a1a104d256e2ac4222144bea022d470ee3574ea2a80", HDBIF_FOLDER),
}

Fetcher = Callable[[str, str, Path], None]   # (Drive folder id, file name, where to write it)


def fetch_from_drive(folder_id: str, name: str, destination: Path) -> None:
    """Download one file of a Drive folder by name, without downloading the rest of the folder."""
    import gdown

    listing = gdown.download_folder(id=folder_id, skip_download=True, quiet=True, use_cookies=False)
    matches = [item for item in listing if Path(item.path).name == name]
    if not matches:
        raise FileNotFoundError(f"{name} is not in the Google Drive folder {folder_id}")
    gdown.download(id=matches[0].id, output=str(destination), quiet=False)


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
    fetch(pin.drive_folder, name, partial)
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
