"""Datasets, client partitioners, continual task streams, and episode sampling.

This module implements the data plane of the federated protocol:

- ``partition_dirichlet`` / ``partition_quantity`` / ``partition_balanced``
  split a labeled dataset across simulated clients with label skew,
  quantity skew, or as a balanced control.
- ``make_task_streams`` gives each client a continual sequence of
  class-grouped tasks that arrive over federation rounds. Task construction
  is *adaptive*: each task receives at least ``min_classes_per_task``
  classes when the client has that many, so extreme label skew yields
  fewer, larger tasks instead of infeasible ones.
- ``EpisodeSampler`` draws deterministic N-way K-shot episodes, with a
  per-call ``n_way`` override so episode width adapts to a task's classes.
- ``make_synthetic_dataset`` provides a zero-download seeded benchmark;
  ``make_cifar100_dataset`` adapts torchvision CIFAR-100 as the real-data
  path (plain CIFAR-100, not the official CIFAR-FS meta-splits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "FewShotDataset",
    "make_synthetic_dataset",
    "make_cifar100_dataset",
    "partition_dirichlet",
    "partition_quantity",
    "partition_balanced",
    "make_partition",
    "ClientStream",
    "make_task_streams",
    "Episode",
    "EpisodeSampler",
]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


@dataclass
class FewShotDataset:
    """A flat few-shot dataset: images (N, C, H, W) float32 in [0, 1], labels (N,)."""

    images: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        if self.images.ndim != 4:
            raise ValueError(
                f"images must have shape (N, C, H, W); got {self.images.shape}"
            )
        if self.labels.ndim != 1 or self.labels.shape[0] != self.images.shape[0]:
            raise ValueError(
                f"labels must be 1-D with length {self.images.shape[0]}; "
                f"got shape {self.labels.shape}"
            )

    @property
    def n_examples(self) -> int:
        return int(self.images.shape[0])

    @property
    def n_classes(self) -> int:
        return int(np.unique(self.labels).size)


def make_synthetic_dataset(
    n_classes: int = 64,
    per_class: int = 60,
    image_size: int = 32,
    seed: int = 0,
    noise_std: float = 0.10,
    low_res: int = 4,
) -> FewShotDataset:
    """Generate a seeded synthetic few-shot dataset.

    Each class has a random low-resolution prototype image that is block-
    upsampled to ``image_size``; examples are the prototype plus Gaussian
    noise. Classes are therefore learnable but not trivially separable,
    which is enough to exercise the full federated protocol with zero
    downloads.
    """
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2; got {n_classes}")
    if per_class < 1:
        raise ValueError(f"per_class must be >= 1; got {per_class}")
    if image_size % low_res != 0:
        raise ValueError(
            f"image_size ({image_size}) must be a multiple of low_res ({low_res})"
        )
    rng = np.random.default_rng(seed)
    scale = image_size // low_res
    low = rng.uniform(0.15, 0.85, size=(n_classes, 3, low_res, low_res)).astype(
        np.float32
    )
    block = np.ones((1, 1, scale, scale), dtype=np.float32)
    protos = np.kron(low, block)  # (n_classes, 3, image_size, image_size)
    labels = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)
    images = protos[labels] + noise_std * rng.standard_normal(
        size=(labels.size, 3, image_size, image_size)
    ).astype(np.float32)
    return FewShotDataset(images=np.clip(images, 0.0, 1.0), labels=labels)


def make_cifar100_dataset(
    root: str = "data", download: bool = True, train: bool = True
) -> FewShotDataset:
    """Load CIFAR-100 via torchvision as a FewShotDataset.

    Note: this is plain torchvision CIFAR-100. It does NOT implement the
    official CIFAR-FS train/val/test meta-class splits, so results on it are
    not directly comparable to published CIFAR-FS numbers.
    """
    try:
        from torchvision.datasets import CIFAR100
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "torchvision is required for the cifar100 adapter. "
            "Install it with: pip install 'fedepisodes[cifar]'"
        ) from exc
    ds = CIFAR100(root=root, train=train, download=download)
    images = np.asarray(ds.data, dtype=np.float32).transpose(0, 3, 1, 2) / 255.0
    labels = np.asarray(ds.targets, dtype=np.int64)
    return FewShotDataset(images=images, labels=labels)


# ---------------------------------------------------------------------------
# Partitioners
# ---------------------------------------------------------------------------


def partition_dirichlet(
    labels: np.ndarray,
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
    min_size: int = 1,
) -> List[np.ndarray]:
    """Partition examples across clients with per-class Dirichlet(alpha) skew.

    For each class, its examples are split across clients with proportions
    drawn from a symmetric Dirichlet(alpha). Small alpha concentrates whole
    classes on few clients (extreme label skew); large alpha approaches a
    balanced split. Empty clients are repaired by moving examples from the
    largest client so that every client holds at least ``min_size`` examples.
    """
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1; got {n_clients}")
    if alpha <= 0:
        raise ValueError(f"dirichlet alpha must be > 0; got {alpha}")
    labels = np.asarray(labels)
    buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        props = rng.dirichlet(np.full(n_clients, float(alpha)))
        cuts = np.clip(
            np.round(np.cumsum(props)[:-1] * idx.size), 0, idx.size
        ).astype(np.int64)
        for client_id, part in enumerate(np.array_split(idx, cuts)):
            buckets[client_id].extend(int(i) for i in part)
    sizes = [len(b) for b in buckets]
    for client_id in range(n_clients):
        while len(buckets[client_id]) < min_size:
            donor = int(np.argmax(sizes))
            if sizes[donor] <= min_size:
                raise ValueError(
                    f"Dirichlet partition cannot guarantee min_size={min_size} "
                    f"examples for each of {n_clients} clients with "
                    f"{sum(sizes)} total examples. Reduce n_clients, reduce "
                    f"min_size, or provide more data."
                )
            buckets[client_id].append(buckets[donor].pop())
            sizes[donor] -= 1
    return [np.array(sorted(b), dtype=np.int64) for b in buckets]


def partition_quantity(
    labels: np.ndarray,
    n_clients: int,
    rng: np.random.Generator,
    concentration: float = 0.5,
) -> List[np.ndarray]:
    """Partition with Dirichlet quantity skew but uniform label proportions."""
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1; got {n_clients}")
    if concentration <= 0:
        raise ValueError(
            f"quantity concentration must be > 0; got {concentration}"
        )
    labels = np.asarray(labels)
    idx = rng.permutation(labels.size)
    props = rng.dirichlet(np.full(n_clients, float(concentration)))
    cuts = np.clip(
        np.round(np.cumsum(props)[:-1] * idx.size), 0, idx.size
    ).astype(np.int64)
    return [np.sort(p).astype(np.int64) for p in np.array_split(idx, cuts)]


def partition_balanced(labels: np.ndarray, n_clients: int) -> List[np.ndarray]:
    """Stratified balanced control split: round-robin within each class."""
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1; got {n_clients}")
    labels = np.asarray(labels)
    buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        for j, i in enumerate(idx):
            buckets[j % n_clients].append(int(i))
    return [np.array(sorted(b), dtype=np.int64) for b in buckets]


def make_partition(
    name: str,
    labels: np.ndarray,
    n_clients: int,
    rng: np.random.Generator,
    *,
    dirichlet_alpha: float = 0.1,
    quantity_concentration: float = 0.5,
) -> List[np.ndarray]:
    """Dispatch to a partitioner by name."""
    if name == "dirichlet":
        return partition_dirichlet(labels, n_clients, dirichlet_alpha, rng)
    if name == "quantity":
        return partition_quantity(labels, n_clients, rng, quantity_concentration)
    if name == "balanced":
        return partition_balanced(labels, n_clients)
    raise ValueError(
        f"unknown partition '{name}'; expected one of "
        f"{{'dirichlet', 'quantity', 'balanced'}}"
    )


# ---------------------------------------------------------------------------
# Continual task streams
# ---------------------------------------------------------------------------


@dataclass
class ClientStream:
    """A client's index set plus its continual schedule of class-grouped tasks."""

    client_id: int
    indices: np.ndarray
    task_classes: List[List[int]]
    arrival_rounds: List[int]

    def arrived_tasks(self, round_idx: int) -> List[int]:
        return [t for t, a in enumerate(self.arrival_rounds) if a <= round_idx]

    def task_indices(self, labels: np.ndarray, task_id: int) -> np.ndarray:
        classes = self.task_classes[task_id]
        mask = np.isin(labels[self.indices], classes)
        return self.indices[mask]

    def active_indices(self, labels: np.ndarray, round_idx: int) -> np.ndarray:
        """Indices of examples belonging to tasks that have arrived by round_idx."""
        arrived = self.arrived_tasks(round_idx)
        if not arrived:
            return np.empty(0, dtype=np.int64)
        classes = [c for t in arrived for c in self.task_classes[t]]
        mask = np.isin(labels[self.indices], classes)
        return self.indices[mask]


def make_task_streams(
    partitions: Sequence[np.ndarray],
    labels: np.ndarray,
    n_tasks: int,
    n_rounds: int,
    rng: np.random.Generator,
    min_classes_per_task: int = 2,
) -> List[ClientStream]:
    """Split each client's classes into continual tasks arriving over rounds.

    Task construction is adaptive to each client's class budget: the client
    receives ``k = max(1, min(n_tasks, n_classes // min_classes_per_task))``
    tasks, so every task holds at least ``min_classes_per_task`` classes
    whenever the client has that many classes in total. A class-poor client
    (e.g. under extreme Dirichlet label skew) therefore gets fewer, larger
    tasks instead of tasks too small for N-way episodes; a client with
    fewer than ``min_classes_per_task`` classes gets a single task with all
    of its classes.

    Task ``t`` arrives at round ``t * max(1, n_rounds // k)`` (clamped to
    the last round), so every client's distribution shifts over the
    federation.
    """
    if n_tasks < 1:
        raise ValueError(f"n_tasks must be >= 1; got {n_tasks}")
    if n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1; got {n_rounds}")
    if min_classes_per_task < 1:
        raise ValueError(
            f"min_classes_per_task must be >= 1; got {min_classes_per_task}"
        )
    labels = np.asarray(labels)
    streams: List[ClientStream] = []
    for client_id, indices in enumerate(partitions):
        classes = np.unique(labels[indices])
        rng.shuffle(classes)
        if classes.size == 0:
            raise ValueError(
                f"client {client_id} received an empty partition; cannot build "
                "a task stream. Provide more data or fewer clients."
            )
        k = max(1, min(n_tasks, classes.size // min_classes_per_task))
        groups = [list(map(int, g)) for g in np.array_split(classes, k)]
        gap = max(1, n_rounds // k)
        arrivals = [min(t * gap, n_rounds - 1) for t in range(k)]
        streams.append(
            ClientStream(
                client_id=client_id,
                indices=np.asarray(indices, dtype=np.int64),
                task_classes=groups,
                arrival_rounds=arrivals,
            )
        )
    return streams


# ---------------------------------------------------------------------------
# Episode sampling
# ---------------------------------------------------------------------------


@dataclass
class Episode:
    """One N-way K-shot episode; labels are remapped to 0..n_way-1."""

    support_idx: np.ndarray
    support_y: np.ndarray
    query_idx: np.ndarray
    query_y: np.ndarray


class EpisodeSampler:
    """Deterministic N-way K-shot episode sampler over a labeled index space.

    Indices produced by :meth:`sample` refer to positions in the ``labels``
    array passed at construction (for a client, that is the client's own
    subset — evaluation never touches other clients' data). ``n_way`` can be
    overridden per :meth:`sample` call so episode width adapts to a
    particular task's class set; feasibility (enough classes, enough
    examples per class) is validated against the restricted pool.
    """

    def __init__(
        self,
        labels: np.ndarray,
        n_way: int,
        k_shot: int,
        q_query: int,
        seed: int = 0,
    ) -> None:
        if n_way < 2:
            raise ValueError(f"n_way must be >= 2; got {n_way}")
        if k_shot < 1:
            raise ValueError(f"k_shot must be >= 1; got {k_shot}")
        if q_query < 1:
            raise ValueError(f"q_query must be >= 1; got {q_query}")
        labels = np.asarray(labels)
        self._by_class: Dict[int, np.ndarray] = {
            int(c): np.flatnonzero(labels == c) for c in np.unique(labels)
        }
        if n_way > len(self._by_class):
            raise ValueError(
                f"n_way={n_way} exceeds the number of classes with data "
                f"({len(self._by_class)}); reduce n_way or provide more classes"
            )
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.seed = seed

    def sample(
        self,
        n_episodes: int,
        rng: Optional[np.random.Generator] = None,
        restrict_classes: Optional[Sequence[int]] = None,
        n_way: Optional[int] = None,
    ) -> List[Episode]:
        """Draw ``n_episodes`` episodes, optionally restricted to given classes.

        ``n_way`` overrides the constructor's episode width for this call
        (e.g. to adapt to a small task); it must be >= 2. Raises
        ``ValueError`` if the restricted pool has too few classes or too few
        examples per class for a ``k_shot + q_query`` episode.
        """
        if n_episodes < 1:
            raise ValueError(f"n_episodes must be >= 1; got {n_episodes}")
        if n_way is None:
            n_way = self.n_way
        if n_way < 2:
            raise ValueError(f"n_way must be >= 2; got {n_way}")
        if rng is None:
            rng = np.random.default_rng(self.seed)
        if restrict_classes is None:
            pool = sorted(self._by_class)
        else:
            pool = sorted({int(c) for c in restrict_classes} & set(self._by_class))
        if len(pool) < n_way:
            raise ValueError(
                f"cannot sample {n_way}-way episodes from {len(pool)} "
                f"available classes; reduce n_way or widen restrict_classes"
            )
        pool_min = min(len(self._by_class[c]) for c in pool)
        if self.k_shot + self.q_query > pool_min:
            raise ValueError(
                f"k_shot + q_query = {self.k_shot + self.q_query} exceeds the "
                f"smallest per-class example count in the pool ({pool_min}); "
                f"reduce the episode size or provide more examples per class"
            )
        episodes: List[Episode] = []
        for _ in range(n_episodes):
            classes = rng.choice(pool, size=n_way, replace=False)
            sup_idx: List[int] = []
            sup_y: List[int] = []
            qry_idx: List[int] = []
            qry_y: List[int] = []
            for j, c in enumerate(classes):
                cand = self._by_class[int(c)]
                picked = rng.choice(cand, size=self.k_shot + self.q_query, replace=False)
                sup = picked[: self.k_shot]
                qry = picked[self.k_shot :]
                sup_idx.extend(int(i) for i in sup)
                sup_y.extend([j] * self.k_shot)
                qry_idx.extend(int(i) for i in qry)
                qry_y.extend([j] * self.q_query)
            episodes.append(
                Episode(
                    support_idx=np.asarray(sup_idx, dtype=np.int64),
                    support_y=np.asarray(sup_y, dtype=np.int64),
                    query_idx=np.asarray(qry_idx, dtype=np.int64),
                    query_y=np.asarray(qry_y, dtype=np.int64),
                )
            )
        return episodes
