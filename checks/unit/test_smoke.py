import pandas as pd

from checks.smoke import stratified


def test_sample_takes_at_most_a_few_images_from_each_subject_across_dataset_and_class_cells():
    images = pd.DataFrame({"dataset": ["a"] * 60 + ["b"] * 60, "label": [0] * 30 + [1] * 30 + [0] * 30 + [1] * 30,
                           "subject": [f"s{i // 10}" for i in range(120)]})     # twelve subjects of ten images
    sample = stratified(images, size=20, seed=0, per_subject=2)
    assert len(sample) == 20 and sample.groupby("subject").size().max() <= 2 and sample.subject.nunique() >= 10
    per_cell = sample.groupby(["dataset", "label"]).size()
    assert len(per_cell) == 4 and per_cell.between(4, 6).all()          # cells are visited in turn, one subject at a time
