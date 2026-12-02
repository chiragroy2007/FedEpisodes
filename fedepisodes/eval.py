"""Episode evaluation, forgetting metrics, and communication accounting.

Episode evaluation adapts its width per task: ``evaluate_tasks`` accepts a
``n_way`` override forwarded to the sampler, and returns ``nan`` (rather
than raising) when a task's class pool cannot support episodes — the run
loop counts such evaluations in ``skipped_evals``. Backward/forward
transfer operate on a *single client's* (rounds x tasks) accuracy matrix
against that client's own arrival schedule; the run loop averages the
per-client values.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Episode, EpisodeSampler

__all__ = [
    "state_dict_bytes",
    "episode_accuracy",
    "evaluate_tasks",
    "backward_transfer",
    "forward_transfer",
]


def state_dict_bytes(state_dict) -> int:
    """Exact serialized size of a state dict: sum of numel * element_size."""
    total = 0
    for value in state_dict.values():
        if torch.is_tensor(value):
            total += value.numel() * value.element_size()
    return int(total)


def episode_accuracy(
    model: nn.Module,
    episode: Episode,
    images: np.ndarray,
    *,
    device: str = "cpu",
    personalize_steps: int = 0,
    personalize_lr: float = 0.01,
    embed_dim: int = 64,
) -> float:
    """Accuracy on one episode's query set.

    ``personalize_steps == 0``: prototypical evaluation — class-mean support
    embeddings act as prototypes and query points classify by nearest
    prototype. ``personalize_steps > 0``: MAML-style personalization — the
    model is copied, a fresh linear head is attached over the embedding, and
    ``personalize_steps`` first-order SGD steps are taken on the support set
    before classifying the query set through the adapted head.
    """
    if personalize_steps < 0:
        raise ValueError(f"personalize_steps must be >= 0; got {personalize_steps}")
    sup_x = torch.as_tensor(images[episode.support_idx], device=device)
    sup_y = torch.as_tensor(episode.support_y, dtype=torch.long, device=device)
    qry_x = torch.as_tensor(images[episode.query_idx], device=device)
    qry_y = torch.as_tensor(episode.query_y, dtype=torch.long, device=device)
    n_way = int(sup_y.max().item()) + 1
    if personalize_steps > 0:
        adapted = copy.deepcopy(model)
        head = nn.Linear(embed_dim, n_way).to(device)
        params = list(adapted.parameters()) + list(head.parameters())
        optimizer = torch.optim.SGD(params, lr=personalize_lr)
        adapted.train()
        for _ in range(personalize_steps):
            optimizer.zero_grad()
            loss = F.cross_entropy(head(adapted(sup_x)), sup_y)
            loss.backward()
            optimizer.step()
        adapted.eval()
        with torch.no_grad():
            pred = head(adapted(qry_x)).argmax(dim=1)
    else:
        model.eval()
        with torch.no_grad():
            sup_e = model(sup_x)
            qry_e = model(qry_x)
            protos = torch.stack(
                [sup_e[sup_y == k].mean(dim=0) for k in range(n_way)]
            )
            pred = torch.cdist(qry_e, protos).argmin(dim=1)
    return float((pred == qry_y).float().mean().item())


def evaluate_tasks(
    model: nn.Module,
    sampler: EpisodeSampler,
    images: np.ndarray,
    *,
    n_episodes: int,
    rng: np.random.Generator,
    restrict_classes: Sequence[int],
    device: str = "cpu",
    personalize_steps: int = 0,
    personalize_lr: float = 0.01,
    embed_dim: int = 64,
    n_way: Optional[int] = None,
) -> float:
    """Mean episode accuracy on one task's classes.

    ``n_way`` overrides the episode width for this task (adaptive episodes).
    Returns ``nan`` when the task's class pool cannot support episodes —
    e.g. a single-class task under extreme label skew — instead of raising;
    callers count such evaluations as skipped.
    """
    try:
        episodes = sampler.sample(
            n_episodes,
            rng=rng,
            restrict_classes=restrict_classes,
            n_way=n_way,
        )
    except ValueError:
        return float("nan")
    accs = [
        episode_accuracy(
            model,
            ep,
            images,
            device=device,
            personalize_steps=personalize_steps,
            personalize_lr=personalize_lr,
            embed_dim=embed_dim,
        )
        for ep in episodes
    ]
    return float(np.mean(accs)) if accs else float("nan")


def backward_transfer(acc_matrix: np.ndarray, arrival_rounds: Sequence[int]) -> float:
    """BWT = mean_t(acc_final[t] - acc_at_arrival[t]); negative means forgetting."""
    acc = np.asarray(acc_matrix, dtype=float)
    n_rounds = acc.shape[0]
    vals: List[float] = []
    for t, arrival in enumerate(arrival_rounds):
        first, last = acc[arrival, t], acc[n_rounds - 1, t]
        if not (np.isnan(first) or np.isnan(last)):
            vals.append(float(last - first))
    return float(np.mean(vals)) if vals else 0.0


def forward_transfer(acc_matrix: np.ndarray, arrival_rounds: Sequence[int]) -> float:
    """FWT = mean_t(acc_at_arrival[t] - acc_round0[t]).

    Round-0 accuracy on a not-yet-arrived task serves as the harness's
    zero-shot baseline; see README for this protocol definition.
    """
    acc = np.asarray(acc_matrix, dtype=float)
    vals: List[float] = []
    for t, arrival in enumerate(arrival_rounds):
        first, base = acc[arrival, t], acc[0, t]
        if not (np.isnan(first) or np.isnan(base)):
            vals.append(float(first - base))
    return float(np.mean(vals)) if vals else 0.0
