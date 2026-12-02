"""Pluggable local objectives and miners.

Built-in losses implement the standard ``loss(embeddings, labels)`` call
convention, which is also the convention of pytorch-metric-learning losses —
so any PML loss can be plugged in via the ``"pml:LossName"`` prefix, and any
PML miner via ``"pml:MinerName"`` (miners are wired through the local
training loop as ``loss(embeddings, labels, indices_tuple)``). Any
``lightly.loss`` objective plugs in via the ``"lightly:LossName"`` prefix, so
SSL methods are used rather than re-implemented. Both plug-ins require the
corresponding optional extra (``[pml]`` / ``[ssl]``).

With ``ssl=True`` the client discards labels, augments each sample twice,
and passes per-sample identity labels, which turns ``ntxent`` into a
standard SimCLR-style label-free objective. The built-in NT-Xent
L2-normalizes embeddings to the unit sphere, per the standard formulation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "NTXentLoss",
    "ContrastiveLoss",
    "TripletLoss",
    "make_loss",
    "make_miner",
    "augment_images",
]


def _pair_masks(labels: torch.Tensor) -> tuple:
    n = labels.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=labels.device)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    return same, ~eye


class NTXentLoss(nn.Module):
    """InfoNCE / NT-Xent on unit-normalized embeddings.

    Embeddings are L2-normalized to the unit sphere before the similarity
    matrix, per the standard NT-Xent/SimCLR formulation; same-label pairs
    are positives, all others negatives.
    """

    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0; got {temperature}")
        self.temperature = float(temperature)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, dim=1)
        sim = z @ z.t() / self.temperature
        same, not_self = _pair_masks(labels)
        pos = same & not_self
        if not pos.any():
            return embeddings.sum() * 0.0
        sim_masked = sim.masked_fill(~not_self, float("-inf"))
        log_denom = torch.logsumexp(sim_masked, dim=1)
        per_pair = log_denom.unsqueeze(1) - sim  # (n, n) NT-Xent terms
        return per_pair[pos].mean()


class ContrastiveLoss(nn.Module):
    """Pairwise margin contrastive loss (Hadsell et al. style)."""

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        if margin <= 0:
            raise ValueError(f"margin must be > 0; got {margin}")
        self.margin = float(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(embeddings, embeddings).pow(2)
        same, not_self = _pair_masks(labels)
        pos = same & not_self
        neg = ~same
        terms = []
        if pos.any():
            terms.append(d2[pos].mean())
        if neg.any():
            terms.append(torch.relu(self.margin - d2[neg]).pow(2).mean())
        if not terms:
            return embeddings.sum() * 0.0
        return torch.stack(terms).mean()


class TripletLoss(nn.Module):
    """Batch-hard triplet loss with margin."""

    def __init__(self, margin: float = 0.2) -> None:
        super().__init__()
        if margin < 0:
            raise ValueError(f"margin must be >= 0; got {margin}")
        self.margin = float(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        d = torch.cdist(embeddings, embeddings)
        same, not_self = _pair_masks(labels)
        pos = same & not_self
        neg = ~same
        valid = pos.any(dim=1) & neg.any(dim=1)
        if not valid.any():
            return embeddings.sum() * 0.0
        hardest_pos = d.masked_fill(~pos, float("-inf")).max(dim=1).values
        hardest_neg = d.masked_fill(~neg, float("inf")).min(dim=1).values
        return torch.relu(hardest_neg[valid] - hardest_pos[valid] + self.margin).mean()


def make_loss(name: str, **kwargs: Any) -> nn.Module:
    """Build a local objective by name.

    Built-ins: ``contrastive``, ``triplet``, ``ntxent``.
    ``"pml:LossName"`` resolves any pytorch-metric-learning loss
    (requires ``pip install 'fedepisodes[pml]'``).
    ``"lightly:LossName"`` resolves any ``lightly.loss`` objective such as
    ``lightly:NTXentLoss`` (requires ``pip install 'fedepisodes[ssl]'``).
    """
    if name.startswith("pml:"):
        try:
            from pytorch_metric_learning import losses as pml_losses
        except ImportError as exc:
            raise ImportError(
                f"loss '{name}' requires pytorch-metric-learning. "
                "Install it with: pip install 'fedepisodes[pml]'"
            ) from exc
        cls = getattr(pml_losses, name[4:], None)
        if cls is None:
            raise ValueError(
                f"pytorch_metric_learning.losses has no attribute '{name[4:]}'"
            )
        return cls(**kwargs)
    if name.startswith("lightly:"):
        try:
            import lightly.loss as lightly_losses
        except ImportError as exc:
            raise ImportError(
                f"loss '{name}' requires lightly. "
                "Install it with: pip install 'fedepisodes[ssl]'"
            ) from exc
        cls = getattr(lightly_losses, name[8:], None)
        if cls is None:
            raise ValueError(
                f"lightly.loss has no attribute '{name[8:]}'"
            )
        return cls(**kwargs)
    if name == "contrastive":
        return ContrastiveLoss(**kwargs)
    if name == "triplet":
        return TripletLoss(**kwargs)
    if name == "ntxent":
        return NTXentLoss(**kwargs)
    raise ValueError(
        f"unknown loss '{name}'; expected 'contrastive', 'triplet', 'ntxent', "
        f"'pml:<PMLLossName>', or 'lightly:<LightlyLossName>'"
    )


def make_miner(name: str, **kwargs: Any):
    """Build a hard-example miner by name (``"pml:MinerName``").

    Miners follow the pytorch-metric-learning convention
    ``miner(embeddings, labels) -> indices_tuple`` and are passed as the third
    argument of a PML loss. Requires ``pip install 'fedepisodes[pml]'``.
    """
    if not name.startswith("pml:"):
        raise ValueError(
            f"unknown miner '{name}'; expected 'pml:<PMLMinerName>'"
        )
    try:
        from pytorch_metric_learning import miners as pml_miners
    except ImportError as exc:
        raise ImportError(
            f"miner '{name}' requires pytorch-metric-learning. "
            "Install it with: pip install 'fedepisodes[pml]'"
        ) from exc
    cls = getattr(pml_miners, name[4:], None)
    if cls is None:
        raise ValueError(
            f"pytorch_metric_learning.miners has no attribute '{name[4:]}'"
        )
    return cls(**kwargs)


def augment_images(images: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Cheap deterministic augmentation: random horizontal flip + pixel noise."""
    n = images.shape[0]
    flip = torch.from_numpy(rng.random(n) < 0.5).to(images.device)
    out = torch.where(flip.view(-1, 1, 1, 1), torch.flip(images, dims=[3]), images)
    noise = torch.from_numpy(
        rng.standard_normal(images.shape).astype(np.float32) * 0.05
    ).to(images.device)
    return torch.clamp(out + noise, 0.0, 1.0)
