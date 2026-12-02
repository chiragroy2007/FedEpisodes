"""Server-side aggregation strategies and participation scheduling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import numpy as np
import torch

__all__ = [
    "Aggregator",
    "FedAvgAggregator",
    "FedProxAggregator",
    "ReptileAggregator",
    "make_aggregator",
    "sample_participants",
]

StateDict = Dict[str, torch.Tensor]
Contribution = Tuple[StateDict, int]


def _weighted_mean(contributions: List[Contribution], template: StateDict) -> StateDict:
    total = float(sum(n for _, n in contributions))
    if total <= 0:
        return {k: v.clone() for k, v in template.items()}
    out: StateDict = {}
    for key, ref in template.items():
        acc = torch.zeros_like(ref, dtype=torch.float64)
        for sd, n in contributions:
            acc = acc + sd[key].double() * (n / total)
        out[key] = acc.to(ref.dtype)
    return out


class Aggregator(ABC):
    """Combines uploaded client state dicts into the next global state."""

    @abstractmethod
    def aggregate(
        self, contributions: List[Contribution], global_state: StateDict
    ) -> StateDict:
        """Aggregate ``(state_dict, n_samples)`` contributions."""
        raise NotImplementedError


class FedAvgAggregator(Aggregator):
    """Sample-weighted parameter mean (McMahan et al. FedAvg)."""

    def aggregate(
        self, contributions: List[Contribution], global_state: StateDict
    ) -> StateDict:
        if not contributions:
            return {k: v.clone() for k, v in global_state.items()}
        return _weighted_mean(contributions, global_state)


class FedProxAggregator(FedAvgAggregator):
    """FedProx aggregation is FedAvg; the proximal term is client-side."""


class ReptileAggregator(Aggregator):
    """Reptile meta-aggregation: interpolate global toward the client mean.

    ``new = (1 - beta) * global + beta * weighted_client_mean`` — one
    gradient-descent-like step toward the inner-loop solution per round.
    """

    def __init__(self, beta: float = 0.1) -> None:
        super().__init__()
        if not 0.0 < beta <= 1.0:
            raise ValueError(f"reptile beta must be in (0, 1]; got {beta}")
        self.beta = float(beta)

    def aggregate(
        self, contributions: List[Contribution], global_state: StateDict
    ) -> StateDict:
        if not contributions:
            return {k: v.clone() for k, v in global_state.items()}
        mean = _weighted_mean(contributions, global_state)
        out: StateDict = {}
        for key, ref in global_state.items():
            mixed = (1.0 - self.beta) * ref.double() + self.beta * mean[key].double()
            out[key] = mixed.to(ref.dtype)
        return out


def make_aggregator(strategy: str, reptile_beta: float = 0.1) -> Aggregator:
    """Build the aggregator matching a strategy name."""
    if strategy == "fedavg":
        return FedAvgAggregator()
    if strategy == "fedprox":
        return FedProxAggregator()
    if strategy == "reptile":
        return ReptileAggregator(reptile_beta)
    raise ValueError(
        f"unknown strategy '{strategy}'; expected one of "
        f"{{'fedavg', 'fedprox', 'reptile', 'local'}}"
    )


def sample_participants(
    n_clients: int,
    fraction: float,
    rng: np.random.Generator,
    min_participants: int = 1,
) -> List[int]:
    """Uniformly sample the participating client ids for one round."""
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1; got {n_clients}")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            f"participation fraction must be in (0, 1]; got {fraction}"
        )
    k = max(min_participants, int(round(fraction * n_clients)))
    k = min(k, n_clients)
    return sorted(int(c) for c in rng.choice(n_clients, size=k, replace=False))
