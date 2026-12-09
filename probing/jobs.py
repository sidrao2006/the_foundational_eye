"""Every probe job of one block: readout x task x probe x split, as listed in the implementation plan."""

import logging
import time
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from common.seeding import derived_rng
from probing.config import ProbingConfig
from probing.probes.logreg import fit_logreg, standardiser
from probing.probes.mlp import fit_mlp
from probing.probes.probe_free import class_separation, cosine_silhouette, knn_attack_share
from probing.probes.tuning import Fold, choose_c
from probing.results import ScoreTable
from probing.rows import NO_LABEL, SplitRows
from probing.splits import shuffled_labels

REAL, SHUFFLE = "real", "shuffle"


@dataclass(frozen=True)
class Problem:
    images: pd.DataFrame              # included images in feature order, with a plain 0..N-1 index
    splits: list[SplitRows]
    codes: dict[str, np.ndarray]      # task -> class number per image (NO_LABEL where not applicable)
    cells: dict[str, np.ndarray]      # single-sensor cell -> rows of its images


@dataclass
class BlockResult:
    scores: ScoreTable
    fits: list[dict] = field(default_factory=list)
    tuning: list[pd.DataFrame] = field(default_factory=list)
    probe_free: list[dict] = field(default_factory=list)


def run_jobs(block: int, readouts: dict[str, Tensor], mlp_readouts: tuple[str, ...], problem: Problem,
             config: ProbingConfig, device: torch.device, logger: logging.Logger, image_ids: pd.Index) -> BlockResult:
    """All jobs of one block. Readouts other than 'patches' are pooled vectors and also get the sensor, dataset, k-NN
    and probe-free jobs; mlp_readouts names the readouts the MLP runs on at this block."""
    run = Run(block, problem, config, device, BlockResult(ScoreTable(image_ids, block)), logger)
    for name, x in readouts.items():
        c = run.logreg_task(name, x, "pad", problem.splits, "all")
        run.single_sensor(name, x, c)
        if name in mlp_readouts:
            run.mlp(name, x)
        if name != "patches":
            for task in ("sensor", "dataset"):
                run.logreg_task(name, x, task, [s for s in problem.splits if s.protocol == "P1"], "all")
            run.knn(name, x)
            run.probe_free(name, x)
    return run.result


class Run:
    """The state shared by the job functions of one block."""

    def __init__(self, block: int, problem: Problem, config: ProbingConfig, device: torch.device, result: BlockResult,
                 logger: logging.Logger):
        self.block, self.problem, self.config, self.device, self.result, self.logger = block, problem, config, device, result, logger
        self.labels = {task: torch.from_numpy(codes).to(device) for task, codes in problem.codes.items()}
        self.n_classes = {task: int(codes.max()) + 1 for task, codes in problem.codes.items()}

    def rows(self, array: np.ndarray) -> Tensor:
        return torch.from_numpy(array).to(self.device)

    def usable(self, task: str, rows: np.ndarray) -> np.ndarray:
        """Rows that take part in a task (images of unknown sensor take no part in the sensor task)."""
        return rows[self.problem.codes[task][rows] != NO_LABEL]

    # ----- logistic probe -----

    def logreg_task(self, readout: str, x: Tensor, task: str, splits: list[SplitRows], subset: str) -> float:
        """Choose C on the P1 folds, then fit real and shuffled-label probes on the given splits; returns the chosen C."""
        settings, n_classes = self.config.logreg, self.n_classes[task]
        folds = [Fold(self.rows(self.usable(task, s.train)), self.rows(self.usable(task, s.test)))
                 for s in self.problem.splits if s.protocol == "P1"]
        c, table = choose_c(x, self.labels[task], folds, n_classes, settings)
        self.result.tuning.append(table.assign(block=self.block, readout=readout, task=task))
        self.logger.info("block %d %s %s: C = %g", self.block, readout, task, c)
        for split in splits:
            self.fit_split(readout, x, task, split, c, subset)
        return c

    def fit_split(self, readout: str, x: Tensor, task: str, split: SplitRows, c: float, subset: str, cell: str | None = None) -> None:
        n_classes, settings = self.n_classes[task], self.config.logreg
        train, test = self.usable(task, split.train), self.usable(task, split.test)
        if len(np.unique(self.problem.codes[task][train])) < 2 or len(test) == 0:
            self.logger.warning("skipped %s %s %s %s: no usable training or test rows", readout, task, split.protocol, split.split_id)
            return
        standard = standardiser(x, self.rows(train), settings.chunk_rows)
        for control, labels in ((REAL, self.labels[task]), (SHUFFLE, torch.from_numpy(split.shuffle[task]).to(self.device))):
            began = time.perf_counter()
            fit = fit_logreg(x, labels, self.rows(train), n_classes, c, settings, standard)
            probabilities = fit.probabilities(x, self.rows(test), settings.chunk_rows).cpu().numpy()
            truth = self.problem.codes[task][test]
            predicted = probabilities.argmax(axis=1)
            score = probabilities[:, 1] if n_classes == 2 else probabilities.max(axis=1)
            self.result.scores.add(test, score, predicted, truth, readout=readout, task=task, subset=subset, probe="logreg",
                                   protocol=split.protocol, split_id=split.split_id, control=control)
            self.record_fit(readout, task, subset, "logreg", split, control, 0, cell, C=c, n_iter=fit.n_iter,
                            converged=fit.converged, loss=fit.loss, n_train=len(train), seconds=time.perf_counter() - began)

    def single_sensor(self, readout: str, x: Tensor, c: float) -> None:
        """PAD inside each single-sensor cell on the P1 folds, with the PAD C of this readout and block."""
        for cell, rows in self.problem.cells.items():
            for fold in (s for s in self.problem.splits if s.protocol == "P1"):
                part = fold.restricted(rows)
                part = replace(part, shuffle={**part.shuffle, "pad": self.cell_shuffle(part, cell)})
                self.fit_split(readout, x, "pad", part, c, "single_sensor", cell)

    def cell_shuffle(self, part: SplitRows, cell: str) -> np.ndarray:
        """Subject-level label shuffle drawn inside the cell, so the cell keeps its own class proportions."""
        train = np.zeros(len(self.problem.images), dtype=bool)
        train[part.train] = True
        rng = derived_rng(self.config.seed, "cell-shuffle", cell, part.split_id)
        labels = shuffled_labels(self.problem.images, "pad", train, rng)
        return labels.fillna(NO_LABEL).to_numpy(dtype=np.int64)

    # ----- MLP, k-NN, probe-free -----

    def mlp(self, readout: str, x: Tensor) -> None:
        settings = self.config.mlp
        for split in self.problem.splits:
            fit_rows, val_rows, test = self.rows(split.fit), self.rows(split.val), split.test
            standard = standardiser(x, fit_rows, self.config.logreg.chunk_rows)
            for seed in settings.seeds:
                began = time.perf_counter()
                fit = fit_mlp(x, self.labels["pad"], fit_rows, val_rows, settings, seed, standard)
                score = fit.attack_probability(x, self.rows(test), self.config.logreg.chunk_rows).cpu().numpy()
                self.result.scores.add(test, score, (score >= 0.5).astype(np.int16), self.problem.codes["pad"][test], seed,
                                       readout=readout, task="pad", subset="all", probe="mlp", protocol=split.protocol,
                                       split_id=split.split_id, control=REAL)
                self.record_fit(readout, "pad", "all", "mlp", split, REAL, seed, None, n_train=len(split.fit),
                                best_epoch=fit.best_epoch, val_loss=fit.val_loss, seconds=time.perf_counter() - began)

    def knn(self, readout: str, x: Tensor) -> None:
        k, chunk = self.config.probe_free.knn_k, self.config.logreg.chunk_rows
        for split in self.problem.splits:
            if len(split.train) < k or len(split.test) == 0:
                self.logger.warning("skipped %s knn %s %s: fewer than k = %d training rows or no test rows", readout, split.protocol, split.split_id, k)
                continue
            began = time.perf_counter()
            score = knn_attack_share(x, self.labels["pad"], self.rows(split.train), self.rows(split.test), k, chunk).cpu().numpy()
            self.result.scores.add(split.test, score, (score >= 0.5).astype(np.int16), self.problem.codes["pad"][split.test],
                                   readout=readout, task="pad", subset="all", probe="knn", protocol=split.protocol,
                                   split_id=split.split_id, control=REAL)
            self.record_fit(readout, "pad", "all", "knn", split, REAL, 0, None, n_train=len(split.train), seconds=time.perf_counter() - began)

    def probe_free(self, readout: str, x: Tensor) -> None:
        labels = self.labels["pad"]
        for measure, value in (("R", class_separation(x, labels)), ("silhouette", cosine_silhouette(x, labels))):
            self.result.probe_free.append({"block": self.block, "readout": readout, "measure": measure, "value": value})

    def record_fit(self, readout, task, subset, probe, split, control, seed, cell, **values) -> None:
        self.result.fits.append({"block": self.block, "readout": readout, "task": task, "subset": subset, "probe": probe,
                                 "protocol": split.protocol, "split_id": split.split_id, "control": control, "seed": seed,
                                 "cell": cell} | values)
