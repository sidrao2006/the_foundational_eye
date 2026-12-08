"""The three things a probe predicts, and how a manifest's text labels become class numbers."""

import pandas as pd

TASKS = ("pad", "sensor", "dataset")
UNKNOWN_SENSOR = "unknown"            # images of unknown sensor take no part in the sensor task


def task_classes(images: pd.DataFrame, task: str) -> list:
    """Class values of a task in class-number order."""
    if task == "pad":
        return [0, 1]
    column = images[task]
    return sorted(column[column != UNKNOWN_SENSOR].unique() if task == "sensor" else column.unique())


def task_codes(images: pd.DataFrame, task: str) -> pd.Series:
    """Class number of every image for a task; missing where the image takes no part (unknown sensor)."""
    if task == "pad":
        return images.label.astype("Int16")
    number = {value: index for index, value in enumerate(task_classes(images, task))}
    return images[task].map(number).astype("Int16")
