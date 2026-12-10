"""One-hidden-layer MLP probe for PAD. All seeds train as one stacked network: each seed keeps its own initialisation,
data order, learning-rate schedule and best epoch, but a step costs one batched forward and backward pass."""

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call, stack_module_state, vmap

from probing.config import MlpSettings
from probing.probes.logreg import Standardiser

BETAS, EPS = (0.9, 0.999), 1e-8                              # Adam defaults of torch.optim.Adam


@dataclass(frozen=True)
class MlpFits:
    """The best-epoch networks of all seeds, stacked along the first dimension."""
    params: dict[str, Tensor]
    template: nn.Module
    standard: Standardiser
    best_epoch: list[int]
    val_loss: list[float]

    def attack_probability(self, x: Tensor, rows: Tensor, chunk_rows: int) -> Tensor:
        """Attack probability of every seed for the given rows, shape (seeds, rows)."""
        with torch.no_grad():
            chunks = [torch.softmax(logits(self.template, self.params, standardised(x, chunk, self.standard), shared=True), dim=2)[..., 1]
                      for chunk in rows.split(chunk_rows)]
        return torch.cat(chunks, dim=1)


def standardised(x: Tensor, rows: Tensor, standard: Standardiser) -> Tensor:
    return (x[rows].float() - standard.mean) / standard.std


def initial_network(n_features: int, hidden: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 2))


def logits(template: nn.Module, params: dict[str, Tensor], inputs: Tensor, shared: bool) -> Tensor:
    """Every seed's network on its own batch (seeds, batch, features), or all on the same batch (shared)."""
    return vmap(lambda p, batch: functional_call(template, p, (batch,)), in_dims=(0, None if shared else 0))(params, inputs)


class StackedAdam:
    """torch.optim.Adam with one learning rate per seed."""

    def __init__(self, params: dict[str, Tensor], lr: float, n_seeds: int):
        self.params, self.steps = params, 0
        self.lr = torch.full((n_seeds,), lr)
        self.mean = {name: torch.zeros_like(p) for name, p in params.items()}
        self.square = {name: torch.zeros_like(p) for name, p in params.items()}

    def step(self) -> None:
        self.steps += 1
        correction1, correction2 = 1 - BETAS[0] ** self.steps, 1 - BETAS[1] ** self.steps
        with torch.no_grad():
            for name, p in self.params.items():
                self.mean[name].mul_(BETAS[0]).add_(p.grad, alpha=1 - BETAS[0])
                self.square[name].mul_(BETAS[1]).addcmul_(p.grad, p.grad, value=1 - BETAS[1])
                step_size = (self.lr / correction1).to(p.device).view(-1, *[1] * (p.dim() - 1))
                p.sub_(step_size * self.mean[name] / (self.square[name].sqrt() / correction2 ** 0.5 + EPS))
                p.grad = None


def fit_mlp(x: Tensor, y: Tensor, train_rows: Tensor, val_rows: Tensor, settings: MlpSettings, seeds: tuple[int, ...],
            standard: Standardiser) -> MlpFits:
    """Linear(D, hidden) - ReLU - Linear(hidden, 2) per seed; unweighted cross-entropy, Adam, learning rate cut when stuck."""
    networks = [initial_network(x.shape[1], settings.hidden, seed).to(x.device) for seed in seeds]
    params, _ = stack_module_state(networks)
    params = {name: p.detach().requires_grad_() for name, p in params.items()}
    template = copy.deepcopy(networks[0]).to("meta")
    optimiser = StackedAdam(params, settings.lr, len(seeds))
    generators = [torch.Generator(device="cpu").manual_seed(seed) for seed in seeds]
    best_loss, best_epoch, stale = [float("inf")] * len(seeds), [0] * len(seeds), [0] * len(seeds)
    best = {name: p.detach().clone() for name, p in params.items()}
    for epoch in range(1, settings.max_epochs + 1):
        orders = torch.stack([train_rows[torch.randperm(len(train_rows), generator=g).to(train_rows.device)] for g in generators])
        for batch in orders.split(settings.batch, dim=1):
            scores = logits(template, params, standardised(x, batch, standard), shared=False)
            F.cross_entropy(scores.transpose(1, 2), y[batch], reduction="none").mean(dim=1).sum().backward()
            optimiser.step()
        for seed, loss in enumerate(validation_losses(template, params, x, y, val_rows, standard, settings.batch)):
            if loss < best_loss[seed]:
                best_loss[seed], best_epoch[seed], stale[seed] = loss, epoch, 0
                for name, p in params.items():
                    best[name][seed] = p.detach()[seed]
                continue
            stale[seed] += 1
            if stale[seed] == settings.plateau_patience:
                optimiser.lr[seed] *= settings.plateau_factor
                stale[seed] = 0
    return MlpFits(best, template, standard, best_epoch, best_loss)


def validation_losses(template: nn.Module, params: dict[str, Tensor], x: Tensor, y: Tensor, rows: Tensor,
                      standard: Standardiser, chunk: int) -> list[float]:
    with torch.no_grad():
        total = sum(F.cross_entropy(logits(template, params, standardised(x, part, standard), shared=True).transpose(1, 2),
                                    y[part].expand(len(next(iter(params.values()))), -1), reduction="none").sum(dim=1)
                    for part in rows.split(chunk))
    return (total / len(rows)).tolist()
