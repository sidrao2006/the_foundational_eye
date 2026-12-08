"""Collect the score and fit rows of one block, and write them as the score tables of the data contract."""

import numpy as np
import pandas as pd

CATEGORY_COLUMNS = ("readout", "task", "subset", "probe", "protocol", "split_id", "control")


class ScoreTable:
    """One row per test image per fit. Text columns are stored as category codes while collecting, to keep memory small."""

    def __init__(self, image_ids: pd.Index, block: int):
        self.image_ids, self.block = image_ids, block
        self.categories: dict[str, dict[str, int]] = {column: {} for column in CATEGORY_COLUMNS}
        self.parts: list[tuple] = []

    def add(self, rows: np.ndarray, score: np.ndarray, pred: np.ndarray, true: np.ndarray, seed: int = 0, **meta: str) -> None:
        codes = [self.categories[column].setdefault(meta[column], len(self.categories[column])) for column in CATEGORY_COLUMNS]
        self.parts.append((rows, score, pred, true, seed, codes))

    def frame(self) -> pd.DataFrame:
        columns = {"image_id": pd.Categorical.from_codes(np.concatenate([p[0] for p in self.parts]), self.image_ids),
                   "block": np.int16(self.block)}
        sizes = [len(part[0]) for part in self.parts]
        for index, column in enumerate(CATEGORY_COLUMNS):
            codes = np.repeat([part[5][index] for part in self.parts], sizes)
            columns[column] = pd.Categorical.from_codes(codes, list(self.categories[column]))
        columns["seed"] = np.repeat(np.array([part[4] for part in self.parts], dtype=np.int8), sizes)
        for name, position, dtype in (("score", 1, np.float32), ("pred", 2, np.int16), ("true", 3, np.int16)):
            columns[name] = np.concatenate([part[position] for part in self.parts]).astype(dtype)
        return pd.DataFrame(columns)[["image_id", "block", *CATEGORY_COLUMNS, "seed", "score", "pred", "true"]]
