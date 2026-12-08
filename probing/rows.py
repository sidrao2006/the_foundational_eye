"""Splits and task labels as row numbers into one model's feature arrays (rows follow features/<model>/index.parquet)."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from probing.splits import TEST, TRAIN, VAL
from probing.tasks import TASKS, task_codes

NO_LABEL = -1


@dataclass(frozen=True)
class SplitRows:
    protocol: str
    split_id: str
    train: np.ndarray             # training and validation rows together: what the logistic probe and k-NN use
    fit: np.ndarray               # training rows only: what the MLP updates on
    val: np.ndarray               # the MLP's early-stopping rows
    test: np.ndarray
    shuffle: dict[str, np.ndarray]    # task -> shuffled label of every row (NO_LABEL outside the training side)

    def restricted(self, rows: np.ndarray) -> "SplitRows":
        """The same split reduced to the given rows (one single-sensor cell)."""
        keep = np.zeros(len(next(iter(self.shuffle.values()))), dtype=bool)
        keep[rows] = True
        part = lambda r: r[keep[r]]
        return replace(self, train=part(self.train), fit=part(self.fit), val=part(self.val), test=part(self.test))


def split_rows(splits: pd.DataFrame, image_ids: pd.Index) -> list[SplitRows]:
    """Every split as row numbers; image_ids is the model's image order."""
    position = image_ids.get_indexer(splits.image_id)
    if (position < 0).any():
        raise ValueError("splits.parquet holds images that are not in the feature index")
    result = []
    for (protocol, split_id), part in splits.assign(position=position).groupby(["protocol", "split_id"], sort=False):
        role, rows = part.role.to_numpy(), part.position.to_numpy()
        shuffle = {}
        for task in TASKS:
            labels = np.full(len(image_ids), NO_LABEL, dtype=np.int64)
            labels[rows] = part[f"shuffle_{task}"].fillna(NO_LABEL).to_numpy(dtype=np.int64)
            shuffle[task] = labels
        result.append(SplitRows(protocol, split_id, rows[(role == TRAIN) | (role == VAL)], rows[role == TRAIN],
                                rows[role == VAL], rows[role == TEST], shuffle))
    return result


def class_numbers(images: pd.DataFrame) -> dict[str, np.ndarray]:
    """Class number of every image for each task; NO_LABEL where the image takes no part."""
    return {task: task_codes(images, task).fillna(NO_LABEL).to_numpy(dtype=np.int64) for task in TASKS}
