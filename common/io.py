"""Reading and writing run files; every write is atomic (temp file, then rename)."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary sibling of path; it is renamed onto path only if the block finishes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_parquet(table: pd.DataFrame, path: Path) -> None:
    with atomic_path(path) as temporary:
        table.to_parquet(temporary, index=False)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def write_text(text: str, path: Path) -> None:
    with atomic_path(path) as temporary:
        temporary.write_text(text)


def write_json(data: Any, path: Path) -> None:
    write_text(json.dumps(data, indent=2), path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_array(array: np.ndarray, path: Path) -> None:
    with atomic_path(path) as temporary, temporary.open("wb") as file:
        np.save(file, array)


def read_array(path: Path) -> np.ndarray:
    """Memory-mapped and read-only, so large feature files are never loaded whole."""
    return np.load(path, mmap_mode="r")


@contextmanager
def create_array(path: Path, shape: tuple[int, ...], dtype: str) -> Iterator[np.ndarray]:
    """A writable memory-mapped .npy file that appears at path only when the block finishes."""
    with atomic_path(path) as temporary:
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=shape)
        yield array
        array.flush()
