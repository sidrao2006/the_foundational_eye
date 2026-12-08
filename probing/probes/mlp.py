"""One-hidden-layer MLP probe for PAD: stopped on a validation subset, best epoch kept."""

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from probing.config import MlpSettings
from probing.probes.logreg import Standardiser


@dataclass(frozen=True)
class MlpFit:
    network: nn.Module
    standard: Standardiser
    best_epoch: int
    val_loss: float

    def attack_probability(self, x: Tensor, rows: Tensor, chunk_rows: int) -> Tensor:
        with torch.no_grad():
            chunks = [torch.softmax(self.network(standardised(x, chunk, self.standard)), dim=1)[:, 1]
                      for chunk in rows.split(chunk_rows)]
        return torch.cat(chunks)


def standardised(x: Tensor, rows: Tensor, standard: Standardiser) -> Tensor:
    return (x[rows].float() - standard.mean) / standard.std


def fit_mlp(x: Tensor, y: Tensor, train_rows: Tensor, val_rows: Tensor, settings: MlpSettings, seed: int,
            standard: Standardiser) -> MlpFit:
    """Linear(D, hidden) - ReLU - Linear(hidden, 2); unweighted cross-entropy, Adam, learning rate cut when stuck."""
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(x.shape[1], settings.hidden), nn.ReLU(), nn.Linear(settings.hidden, 2)).to(x.device)
    optimiser = torch.optim.Adam(network.parameters(), lr=settings.lr)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_loss, best_epoch, best_state, stale = float("inf"), 0, copy.deepcopy(network.state_dict()), 0
    for epoch in range(1, settings.max_epochs + 1):
        network.train()
        order = train_rows[torch.randperm(len(train_rows), generator=generator).to(train_rows.device)]
        for batch in order.split(settings.batch):
            optimiser.zero_grad()
            F.cross_entropy(network(standardised(x, batch, standard)), y[batch]).backward()
            optimiser.step()
        loss = validation_loss(network, x, y, val_rows, standard, settings.batch)
        if loss < best_loss:
            best_loss, best_epoch, best_state, stale = loss, epoch, copy.deepcopy(network.state_dict()), 0
            continue
        stale += 1
        if stale == settings.plateau_patience:
            for group in optimiser.param_groups:
                group["lr"] *= settings.plateau_factor
            stale = 0
    network.load_state_dict(best_state)
    return MlpFit(network.eval(), standard, best_epoch, best_loss)


def validation_loss(network: nn.Module, x: Tensor, y: Tensor, rows: Tensor, standard: Standardiser, chunk: int) -> float:
    network.eval()
    with torch.no_grad():
        total = sum(F.cross_entropy(network(standardised(x, part, standard)), y[part], reduction="sum").item()
                    for part in rows.split(chunk))
    return total / len(rows)
