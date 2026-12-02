"""Configuration, run orchestration, and JSON/CSV export.

``run(config)`` executes the full federated protocol: partition, build
adaptive continual task streams, iterate rounds (participation -> local
training -> aggregation -> episode evaluation), then compute per-client
forgetting metrics and communication totals. Every stage is seeded;
per-client and per-round RNGs are derived from the master seed so runs are
bit-reproducible per platform.

Feasibility policy: task streams adapt to each client's class budget
(tasks hold at least ``n_way`` classes when possible), episode width adapts
per task, and client-task evaluations that cannot form a >=2-way episode
are skipped and counted in ``skipped_evals`` rather than aborting the run —
so the extreme-label-skew arms of the benchmark matrix execute end-to-end.
BWT/FWT are computed per client against that client's own arrival schedule
and averaged over evaluable clients. ``strategy: local`` records zero
communication bytes (there is no server).
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

from .client import local_train
from .data import (
    EpisodeSampler,
    FewShotDataset,
    make_cifar100_dataset,
    make_partition,
    make_synthetic_dataset,
    make_task_streams,
)
from .eval import (
    backward_transfer,
    evaluate_tasks,
    forward_transfer,
    state_dict_bytes,
)
from .losses import make_loss, make_miner
from .model import SmallCNN
from .server import make_aggregator, sample_participants

__all__ = ["RunConfig", "RoundRecord", "RunResult", "load_config", "run"]


@dataclass
class RunConfig:
    """All knobs of one benchmark run."""

    # data
    dataset: str = "synthetic"  # synthetic | cifar100
    synthetic_n_classes: int = 64
    synthetic_per_class: int = 60
    synthetic_image_size: int = 32
    cifar_root: str = "data"
    # partitioning
    n_clients: int = 20
    partition: str = "dirichlet"  # dirichlet | quantity | balanced
    dirichlet_alpha: float = 0.1
    quantity_concentration: float = 0.5
    # continual stream
    n_tasks: int = 4
    # federation
    n_rounds: int = 20
    strategy: str = "fedavg"  # fedavg | fedprox | reptile | local
    participation_fraction: float = 0.1
    prox_mu: float = 0.01
    reptile_beta: float = 0.1
    # local training
    local_epochs: int = 1
    batch_size: int = 32
    lr: float = 0.01
    loss: str = "contrastive"  # contrastive | triplet | ntxent | pml:<Name> | lightly:<Name>
    loss_kwargs: Dict[str, Any] = field(default_factory=dict)
    miner: Optional[str] = None  # e.g. "pml:MultiSimilarityMiner" (needs pml: loss)
    miner_kwargs: Dict[str, Any] = field(default_factory=dict)
    ssl: bool = False
    # model
    embed_dim: int = 64
    # evaluation
    n_way: int = 5
    k_shot: int = 2
    q_query: int = 4
    eval_episodes: int = 10
    personalize_steps: int = 0
    personalize_lr: float = 0.01
    # run
    seed: int = 0
    device: str = "cpu"
    output_dir: str = "fedepisodes_results"

    def validate(self) -> None:
        if self.dataset not in ("synthetic", "cifar100"):
            raise ValueError(
                f"dataset must be 'synthetic' or 'cifar100'; got '{self.dataset}'"
            )
        if self.partition not in ("dirichlet", "quantity", "balanced"):
            raise ValueError(
                f"partition must be one of {{'dirichlet','quantity','balanced'}}; "
                f"got '{self.partition}'"
            )
        if self.strategy not in ("fedavg", "fedprox", "reptile", "local"):
            raise ValueError(
                f"strategy must be one of {{'fedavg','fedprox','reptile','local'}}; "
                f"got '{self.strategy}'"
            )
        for name, value in (
            ("n_clients", self.n_clients),
            ("n_rounds", self.n_rounds),
            ("n_tasks", self.n_tasks),
            ("local_epochs", self.local_epochs),
            ("batch_size", self.batch_size),
            ("eval_episodes", self.eval_episodes),
        ):
            if value < 1:
                raise ValueError(f"{name} must be >= 1; got {value}")
        if not 0.0 < self.participation_fraction <= 1.0:
            raise ValueError(
                f"participation_fraction must be in (0, 1]; "
                f"got {self.participation_fraction}"
            )
        if self.n_way < 2:
            raise ValueError(f"n_way must be >= 2; got {self.n_way}")
        if self.k_shot < 1 or self.q_query < 1:
            raise ValueError(
                f"k_shot and q_query must be >= 1; got "
                f"{self.k_shot} and {self.q_query}"
            )
        if self.personalize_steps < 0:
            raise ValueError(
                f"personalize_steps must be >= 0; got {self.personalize_steps}"
            )
        if self.miner is not None:
            if not self.loss.startswith("pml:"):
                raise ValueError(
                    f"miner requires a 'pml:' loss that accepts "
                    f"(embeddings, labels, indices_tuple); got loss '{self.loss}'"
                )
            if not self.miner.startswith("pml:"):
                raise ValueError(
                    f"miner must be a 'pml:<MinerName>'; got '{self.miner}'"
                )
        if self.ssl and not (
            self.loss == "ntxent"
            or self.loss.startswith(("pml:", "lightly:"))
        ):
            raise ValueError(
                f"ssl=True requires a loss where per-sample identity labels form "
                f"positives (e.g. 'ntxent', a 'pml:' or a 'lightly:' contrastive "
                f"loss); got '{self.loss}'"
            )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class RoundRecord:
    """Per-round telemetry."""

    round_idx: int
    participants: List[int]
    uploaded_bytes: int
    downloaded_bytes: int
    task_accs: List[float]
    mean_acc: float


def _matrix_to_lists(matrix: np.ndarray) -> List[List[Optional[float]]]:
    return [
        [None if np.isnan(v) else float(v) for v in row] for row in matrix
    ]


class RunResult:
    """Everything needed to re-derive every summary number of a run."""

    def __init__(
        self,
        config: RunConfig,
        rounds: List[RoundRecord],
        acc_matrix: np.ndarray,
        client_acc_matrices: Dict[int, np.ndarray],
        client_arrival_rounds: Dict[int, List[int]],
        bwt: float,
        fwt: float,
        client_bwt: List[float],
        client_fwt: List[float],
        skipped_evals: int,
        total_uploaded_bytes: int,
        total_downloaded_bytes: int,
        wall_time_seconds: float,
    ) -> None:
        self.config = config
        self.rounds = rounds
        self.acc_matrix = acc_matrix
        self.client_acc_matrices = client_acc_matrices
        self.client_arrival_rounds = client_arrival_rounds
        self.bwt = bwt
        self.fwt = fwt
        self.client_bwt = client_bwt
        self.client_fwt = client_fwt
        self.skipped_evals = skipped_evals
        self.total_uploaded_bytes = total_uploaded_bytes
        self.total_downloaded_bytes = total_downloaded_bytes
        self.wall_time_seconds = wall_time_seconds

    @property
    def final_acc(self) -> float:
        row = self.acc_matrix[-1]
        valid = row[~np.isnan(row)]
        return float(valid.mean()) if valid.size else float("nan")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "summary": {
                "strategy": self.config.strategy,
                "partition": self.config.partition,
                "dirichlet_alpha": self.config.dirichlet_alpha,
                "n_clients": self.config.n_clients,
                "n_rounds": self.config.n_rounds,
                "final_acc": self.final_acc,
                "bwt": self.bwt,
                "fwt": self.fwt,
                "skipped_evals": self.skipped_evals,
                "total_uploaded_bytes": self.total_uploaded_bytes,
                "total_downloaded_bytes": self.total_downloaded_bytes,
                "wall_time_seconds": self.wall_time_seconds,
            },
            "client_arrival_rounds": {
                str(k): v for k, v in self.client_arrival_rounds.items()
            },
            "client_transfer": {"bwt": self.client_bwt, "fwt": self.client_fwt},
            "acc_matrix": _matrix_to_lists(self.acc_matrix),
            "client_acc_matrices": {
                str(k): _matrix_to_lists(m)
                for k, m in self.client_acc_matrices.items()
            },
            "rounds": [dataclasses.asdict(r) for r in self.rounds],
        }


def load_config(path: str) -> RunConfig:
    """Load and validate a YAML run config; unknown keys are an error."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"config file {path} must contain a YAML mapping")
    known = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(
            f"unknown config keys: {unknown}; supported keys: {sorted(known)}"
        )
    config = RunConfig(**raw)
    config.validate()
    return config


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_dataset(config: RunConfig) -> FewShotDataset:
    if config.dataset == "synthetic":
        return make_synthetic_dataset(
            n_classes=config.synthetic_n_classes,
            per_class=config.synthetic_per_class,
            image_size=config.synthetic_image_size,
            seed=config.seed,
        )
    return make_cifar100_dataset(root=config.cifar_root)


def run(config: RunConfig) -> RunResult:
    """Execute one fully seeded federated benchmark run."""
    config.validate()
    start = time.time()
    _seed_everything(config.seed)
    rng = np.random.default_rng(config.seed)

    dataset = _make_dataset(config)
    partitions = make_partition(
        config.partition,
        dataset.labels,
        config.n_clients,
        rng,
        dirichlet_alpha=config.dirichlet_alpha,
        quantity_concentration=config.quantity_concentration,
    )
    # Adaptive task streams: each task holds >= n_way classes when the
    # client has that many, so extreme label skew yields fewer, larger
    # tasks instead of infeasible ones.
    streams = make_task_streams(
        partitions,
        dataset.labels,
        config.n_tasks,
        config.n_rounds,
        rng,
        min_classes_per_task=config.n_way,
    )
    n_tasks = max(len(s.task_classes) for s in streams)

    # Clients with a single class cannot form >=2-way episodes; they are
    # excluded from evaluation and from transfer metrics (counted as
    # skipped per round/task below).
    samplers: Dict[int, EpisodeSampler] = {}
    for s in streams:
        client_labels = dataset.labels[s.indices]
        n_cls = int(np.unique(client_labels).size)
        if n_cls < 2:
            continue
        samplers[s.client_id] = EpisodeSampler(
            client_labels,
            n_way=min(config.n_way, n_cls),
            k_shot=config.k_shot,
            q_query=config.q_query,
            seed=config.seed,
        )

    device = config.device
    model = SmallCNN(config.embed_dim).to(device)
    loss_fn = make_loss(config.loss, **config.loss_kwargs)
    miner_fn = (
        make_miner(config.miner, **config.miner_kwargs)
        if config.miner is not None
        else None
    )
    aggregator = make_aggregator(config.strategy, config.reptile_beta)
    global_state = copy.deepcopy(model.state_dict())
    client_states = {
        s.client_id: copy.deepcopy(global_state) for s in streams
    }

    n_rounds = config.n_rounds
    sums = np.zeros((n_rounds, n_tasks))
    counts = np.zeros((n_rounds, n_tasks))
    client_acc = {
        s.client_id: np.full(
            (n_rounds, len(s.task_classes)), np.nan
        )
        for s in streams
    }
    records: List[RoundRecord] = []
    total_up = 0
    total_down = 0
    skipped_evals = 0

    for round_idx in range(n_rounds):
        participants = sample_participants(
            config.n_clients, config.participation_fraction, rng
        )
        contributions = []
        uploaded = 0
        downloaded = 0
        for cid in participants:
            stream = streams[cid]
            base = (
                client_states[cid]
                if config.strategy == "local"
                else global_state
            )
            model.load_state_dict(base)
            if config.strategy != "local":
                downloaded += state_dict_bytes(base)
            idx = stream.active_indices(dataset.labels, round_idx)
            if idx.size == 0:
                continue
            client_rng = np.random.default_rng([config.seed, cid, round_idx])
            n_samples = local_train(
                model,
                dataset.images[idx],
                dataset.labels[idx],
                loss_fn=loss_fn,
                epochs=config.local_epochs,
                batch_size=config.batch_size,
                lr=config.lr,
                rng=client_rng,
                prox_mu=(config.prox_mu if config.strategy == "fedprox" else 0.0),
                global_params=(base if config.strategy == "fedprox" else None),
                ssl=config.ssl,
                miner_fn=miner_fn,
                device=device,
            )
            new_state = copy.deepcopy(model.state_dict())
            if config.strategy == "local":
                # No server: the client keeps its weights; no bytes move.
                client_states[cid] = new_state
            else:
                uploaded += state_dict_bytes(new_state)
                contributions.append((new_state, n_samples))
        if config.strategy != "local" and contributions:
            global_state = aggregator.aggregate(contributions, global_state)
        total_up += uploaded
        total_down += downloaded

        for s in streams:
            model.load_state_dict(
                client_states[s.client_id]
                if config.strategy == "local"
                else global_state
            )
            eval_rng = np.random.default_rng(
                [config.seed, round_idx, s.client_id]
            )
            for task_id, classes in enumerate(s.task_classes):
                acc = float("nan")
                if s.client_id in samplers:
                    task_n_way = min(config.n_way, len(classes))
                    if task_n_way >= 2:
                        acc = evaluate_tasks(
                            model,
                            samplers[s.client_id],
                            dataset.images[s.indices],
                            n_episodes=config.eval_episodes,
                            rng=eval_rng,
                            restrict_classes=classes,
                            device=device,
                            personalize_steps=config.personalize_steps,
                            personalize_lr=config.personalize_lr,
                            embed_dim=config.embed_dim,
                            n_way=task_n_way,
                        )
                if np.isfinite(acc):
                    sums[round_idx, task_id] += acc
                    counts[round_idx, task_id] += 1
                else:
                    skipped_evals += 1
                client_acc[s.client_id][round_idx, task_id] = acc

        row = sums[round_idx] / np.maximum(counts[round_idx], 1.0)
        row[counts[round_idx] == 0] = np.nan
        records.append(
            RoundRecord(
                round_idx=round_idx,
                participants=participants,
                uploaded_bytes=uploaded,
                downloaded_bytes=downloaded,
                task_accs=[float(v) for v in row],
                mean_acc=float(np.nanmean(row)) if np.isfinite(row).any() else float("nan"),
            )
        )

    acc_matrix = sums / np.maximum(counts, 1.0)
    acc_matrix[counts == 0] = np.nan

    # Per-client transfer metrics against each client's own arrival schedule,
    # averaged over clients with any evaluable task.
    client_bwt: List[float] = []
    client_fwt: List[float] = []
    for s in streams:
        matrix = client_acc[s.client_id]
        if np.isfinite(matrix).any():
            client_bwt.append(backward_transfer(matrix, s.arrival_rounds))
            client_fwt.append(forward_transfer(matrix, s.arrival_rounds))
    bwt = float(np.mean(client_bwt)) if client_bwt else float("nan")
    fwt = float(np.mean(client_fwt)) if client_fwt else float("nan")

    return RunResult(
        config=config,
        rounds=records,
        acc_matrix=acc_matrix,
        client_acc_matrices=client_acc,
        client_arrival_rounds={
            s.client_id: list(s.arrival_rounds) for s in streams
        },
        bwt=bwt,
        fwt=fwt,
        client_bwt=client_bwt,
        client_fwt=client_fwt,
        skipped_evals=skipped_evals,
        total_uploaded_bytes=total_up,
        total_downloaded_bytes=total_down,
        wall_time_seconds=time.time() - start,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_json(result: RunResult, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2)


def export_csv(result: RunResult, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n_tasks = result.acc_matrix.shape[1]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = [
            "round",
            "n_participants",
            "uploaded_bytes",
            "downloaded_bytes",
            "mean_acc",
        ] + [f"acc_task_{t}" for t in range(n_tasks)]
        writer.writerow(header)
        for rec in result.rounds:
            writer.writerow(
                [
                    rec.round_idx,
                    len(rec.participants),
                    rec.uploaded_bytes,
                    rec.downloaded_bytes,
                    f"{rec.mean_acc:.6f}",
                ]
                + [f"{a:.6f}" for a in rec.task_accs]
            )


def render_markdown(result: RunResult) -> str:
    """Render a one-row summary table for a single run."""
    s = result.to_dict()["summary"]
    lines = [
        "| strategy | partition | alpha | clients | rounds | final acc | BWT | FWT | skipped evals | uploaded (MB) | downloaded (MB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        (
            f"| {s['strategy']} | {s['partition']} | {s['dirichlet_alpha']} | "
            f"{s['n_clients']} | {s['n_rounds']} | {s['final_acc']:.4f} | "
            f"{result.bwt:+.4f} | {result.fwt:+.4f} | {s['skipped_evals']} | "
            f"{result.total_uploaded_bytes / 1e6:.3f} | "
            f"{result.total_downloaded_bytes / 1e6:.3f} |"
        ),
    ]
    return "\n".join(lines)
