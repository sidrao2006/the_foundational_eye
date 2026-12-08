"""Logistic regression with L-BFGS, in the scikit-learn convention.

Minimise C * sum_i w_{y_i} * loss_i + 0.5 * ||W||^2 (bias not penalised), with balanced class weights
w_k = n / (K * n_k). Binary problems use a sigmoid, more than two classes a softmax.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from probing.config import LogregSettings

MIN_STD = 1e-6


@dataclass(frozen=True)
class Standardiser:
    mean: Tensor                  # [D], over the training rows
    std: Tensor                   # [D]; features with std below MIN_STD get 1


@dataclass(frozen=True)
class LogregFit:
    weight: Tensor                # [D, outputs]; logits = x @ weight + bias on the raw features
    bias: Tensor
    start: tuple[Tensor, Tensor]  # parameters in standardised space, to warm-start the next C
    n_iter: int
    converged: bool
    loss: float

    def probabilities(self, x: Tensor, rows: Tensor, chunk_rows: int) -> Tensor:
        """[len(rows), classes]; for a binary fit the columns are bona fide and attack."""
        chunks = []
        for chunk in rows.split(chunk_rows):
            logits = x[chunk].float() @ self.weight + self.bias
            chunks.append(torch.sigmoid(logits) if logits.shape[1] == 1 else torch.softmax(logits, dim=1))
        probs = torch.cat(chunks)
        return torch.cat([1 - probs, probs], dim=1) if probs.shape[1] == 1 else probs


def standardiser(x: Tensor, rows: Tensor, chunk_rows: int) -> Standardiser:
    """Mean and standard deviation of every feature over the training rows, accumulated in fp32 (two passes)."""
    total = torch.zeros(x.shape[1], device=x.device)
    for chunk in rows.split(chunk_rows):
        total += x[chunk].float().sum(dim=0)
    mean = total / len(rows)
    squares = torch.zeros_like(total)
    for chunk in rows.split(chunk_rows):
        squares += (x[chunk].float() - mean).square().sum(dim=0)
    std = (squares / len(rows)).sqrt()
    return Standardiser(mean, torch.where(std < MIN_STD, torch.ones_like(std), std))


def fit_logreg(x: Tensor, y: Tensor, rows: Tensor, n_classes: int, c: float, settings: LogregSettings,
               standard: Standardiser, start: tuple[Tensor, Tensor] | None = None) -> LogregFit:
    """Fit on x[rows], y[rows] (y holds class numbers). x stays as stored; standardisation is folded into the weights."""
    outputs = 1 if n_classes == 2 else n_classes
    counts = torch.bincount(y[rows], minlength=n_classes).float()
    class_weight = len(rows) / (n_classes * counts.clamp(min=1))
    weight, bias = (p.clone() for p in start) if start else (torch.zeros(x.shape[1], outputs, device=x.device),
                                                              torch.zeros(outputs, device=x.device))
    weight.requires_grad_(), bias.requires_grad_()

    def folded() -> tuple[Tensor, Tensor]:
        raw_weight = weight / standard.std[:, None]
        return raw_weight, bias - standard.mean @ raw_weight

    def closure() -> Tensor:
        optimiser.zero_grad()
        total = 0.5 * weight.square().sum()
        total.backward()
        total = total.detach()
        for chunk in rows.split(settings.chunk_rows):
            raw_weight, raw_bias = folded()
            logits = x[chunk].float() @ raw_weight + raw_bias
            target = y[chunk]
            losses = (F.binary_cross_entropy_with_logits(logits[:, 0], target.float(), reduction="none")
                      if outputs == 1 else F.cross_entropy(logits, target, reduction="none"))
            chunk_loss = c * (class_weight[target] * losses).sum()
            chunk_loss.backward()
            total += chunk_loss.detach()
        return total

    optimiser = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=settings.max_iter, max_eval=5 * settings.max_iter,
                                  tolerance_grad=settings.tol_grad, history_size=settings.history,
                                  line_search_fn="strong_wolfe")
    loss = optimiser.step(closure)
    state = optimiser.state[optimiser._params[0]]
    with torch.no_grad():
        raw_weight, raw_bias = folded()
    return LogregFit(raw_weight.detach(), raw_bias.detach(), (weight.detach(), bias.detach()), state["n_iter"],
                     state["n_iter"] < settings.max_iter and state["func_evals"] < 5 * settings.max_iter, float(loss))
