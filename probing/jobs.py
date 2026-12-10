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


def run_jobs(block: int, readouts: dict[str, Tensor], mlp_readouts: tuple[str, ...], problem: Problem,
             config: ProbingConfig, device: torch.device, logger: logging.Logger, image_ids: pd.Index) -> BlockResult:
    """All jobs of one block. Readouts other than 'patches' are pooled vectors and also get the sensor and dataset
    jobs; mlp_readouts names the readouts the MLP runs on at this block."""
    run = Run(block, problem, config, device, BlockResult(ScoreTable(image_ids, block)), logger)
    for name, x in readouts.items():
        c = run.logreg_task(name, x, "pad", problem.splits, "all")
        run.single_sensor(name, x, c)
        if name in mlp_readouts:
            run.mlp(name, x)
        if name != "patches":
            for task in ("sensor", "dataset"):
                run.logreg_task(name, x, task, [s for s in problem.splits if s.protocol == "P1"], "all")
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
        began = time.perf_counter()
        for split in splits:
            self.fit_split(readout, x, task, split, c, subset)
        self.logger.info("block %d | %s | %s | logistic regression, C = %g: %d splits, real and shuffled labels, %.0f s",
                         self.block, readout, task, c, len(splits), time.perf_counter() - began)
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
        began = time.perf_counter()
        for cell, rows in self.problem.cells.items():
            for fold in (s for s in self.problem.splits if s.protocol == "P1"):
                part = fold.restricted(rows)
                part = replace(part, shuffle={**part.shuffle, "pad": self.cell_shuffle(part, cell)})
                self.fit_split(readout, x, "pad", part, c, "single_sensor", cell)
        self.logger.info("block %d | %s | pad | single-sensor logistic regression: %d cells, %.0f s",
                         self.block, readout, len(self.problem.cells), time.perf_counter() - began)

    def cell_shuffle(self, part: SplitRows, cell: str) -> np.ndarray:
        """Subject-level label shuffle drawn inside the cell, so the cell keeps its own class proportions."""
        train = np.zeros(len(self.problem.images), dtype=bool)
        train[part.train] = True
        rng = derived_rng(self.config.seed, "cell-shuffle", cell, part.split_id)
        labels = shuffled_labels(self.problem.images, "pad", train, rng)
        return labels.fillna(NO_LABEL).to_numpy(dtype=np.int64)

    # ----- MLP -----

    def mlp(self, readout: str, x: Tensor) -> None:
        """The MLP of every seed on the PAD splits of P1 and P2, trained together."""
        settings, chunk_rows = self.config.mlp, self.config.logreg.chunk_rows
        splits = [s for s in self.problem.splits if s.protocol in settings.protocols]
        began = time.perf_counter()
        for split in splits:
            fit_rows, val_rows, test = self.rows(split.fit), self.rows(split.val), split.test
            fit_began = time.perf_counter()
            fits = fit_mlp(x, self.labels["pad"], fit_rows, val_rows, settings, settings.seeds, standardiser(x, fit_rows, chunk_rows))
            scores = fits.attack_probability(x, self.rows(test), chunk_rows).cpu().numpy()
            seconds = (time.perf_counter() - fit_began) / len(settings.seeds)
            for k, seed in enumerate(settings.seeds):
                self.result.scores.add(test, scores[k], (scores[k] >= 0.5).astype(np.int16), self.problem.codes["pad"][test], seed,
                                       readout=readout, task="pad", subset="all", probe="mlp", protocol=split.protocol,
                                       split_id=split.split_id, control=REAL)
                self.record_fit(readout, "pad", "all", "mlp", split, REAL, seed, None, n_train=len(split.fit),
                                best_epoch=fits.best_epoch[k], val_loss=fits.val_loss[k], seconds=seconds)
        self.logger.info("block %d | %s | pad | MLP on %s: %d splits, %d seeds stacked, %.0f s", self.block, readout,
                         "+".join(settings.protocols), len(splits), len(settings.seeds), time.perf_counter() - began)

    def record_fit(self, readout, task, subset, probe, split, control, seed, cell, **values) -> None:
        self.result.fits.append({"block": self.block, "readout": readout, "task": task, "subset": subset, "probe": probe,
                                 "protocol": split.protocol, "split_id": split.split_id, "control": control, "seed": seed,
                                 "cell": cell} | values)
