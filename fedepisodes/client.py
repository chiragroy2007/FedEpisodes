"""Client-side local training loop.

Wraps any ``loss(embeddings, labels)`` objective (built-in,
pytorch-metric-learning, or lightly). Supports:

- supervised metric learning on the client's own labeled examples;
- label-free self-supervised training (``ssl=True``): two augmented views
  per sample with per-sample identity labels;
- optional pytorch-metric-learning miners, wired through the PML convention
  ``loss(embeddings, labels, indices_tuple)``;
- the FedProx proximal regularizer toward the received global weights.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from .losses import augment_images

__all__ = ["local_train"]


def local_train(
    model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    *,
    loss_fn: Any,
    epochs: int = 1,
    batch_size: int = 32,
    lr: float = 0.01,
    rng: Optional[np.random.Generator] = None,
    prox_mu: float = 0.0,
    global_params: Optional[Dict[str, torch.Tensor]] = None,
    ssl: bool = False,
    miner_fn: Any = None,
    device: str = "cpu",
) -> int:
    """Train ``model`` in-place on the client's local data; return sample count.

    ``prox_mu > 0`` (FedProx) adds ``mu/2 * ||w - w_global||^2`` using
    ``global_params`` (the state dict the client downloaded this round).
    ``miner_fn`` (a pytorch-metric-learning miner) produces an indices tuple
    passed as the third argument of ``loss_fn``; it requires a loss that
    accepts ``(embeddings, labels, indices_tuple)`` (i.e. a ``pml:`` loss).
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1; got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}")
    if rng is None:
        rng = np.random.default_rng()
    n = images.shape[0]
    if n == 0:
        return 0
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            x = torch.as_tensor(images[idx]).to(device)
            if ssl:
                x = torch.cat([augment_images(x, rng), augment_images(x, rng)], dim=0)
                y = torch.arange(idx.size, device=device).repeat(2)
            else:
                y = torch.as_tensor(labels[idx], dtype=torch.long).to(device)
            emb = model(x)
            if miner_fn is not None:
                indices = miner_fn(emb, y)
                loss = loss_fn(emb, y, indices)
            else:
                loss = loss_fn(emb, y)
            if prox_mu > 0.0 and global_params is not None:
                prox = x.new_zeros(())
                for name, p in model.named_parameters():
                    g = global_params[name].to(p.device)
                    prox = prox + (p - g).pow(2).sum()
                loss = loss + 0.5 * prox_mu * prox
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return n
