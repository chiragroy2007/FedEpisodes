# FedEpisodes

A single-node simulation and benchmarking harness for **federated, continual, few-shot learning of embedding models**, with plug-in self-supervised and metric-learning objectives, Reptile meta-aggregation, MAML-style personalization, per-client forgetting metrics, and communication byte accounting.

## Problem

Embedding and retrieval models increasingly must learn from data that is naturally distributed across users or sites, where each holder has few labeled examples and distributions shift over time. The pieces exist in the open-source landscape — composable contrastive losses and retrieval metrics, self-supervised building blocks, centralized continual-learning agent infrastructure, and scattered requests for MAML/Reptile fast adaptation — but nothing composes them under a federated protocol. There is no lightweight, reproducible way to quantify the core trade-offs (label skew vs. accuracy, rounds vs. communication bytes, fast adaptation vs. forgetting) for this setting.

FedEpisodes is not a claim of inventing federated or few-shot learning. The contribution is a **missing evaluation composition**: client partitioning and aggregation, per-client continual task streams with forgetting metrics, N-way K-shot episode evaluation, plug-in self-supervised/metric local objectives, and meta-learning aggregation (Reptile) plus MAML-style personalization, with communication accounting, in one reproducible harness.

## Evidence

The motivation is a documented gap in a supplied repository landscape:

- Across twelve supplied current repositories, matched topic evidence never includes **federated-learning**: continual-learning appears in eight, meta-learning in two, self-supervised-learning in two, and few-shot-learning in one — federated-learning appears in zero ([landscape aggregate](https://github.com/rsi-gear/gear)).
- [pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning) supplies composable losses, miners, samplers, and retrieval metrics explicitly designed for use in your own training loop — but its documented scope is single-process, with no client partitioning, aggregation, or communication concepts. FedEpisodes is that training loop: its **losses and miners** plug in directly (see Limitations for the samplers/retrieval-metrics scope).
- [lightly](https://github.com/lightly-ai/lightly) exposes low-level self-supervised loss functions, again with no client-partitioned or federated training in its documented scope. FedEpisodes plugs in lightly losses (e.g. `lightly:NTXentLoss`) via the optional `[ssl]` extra instead of re-implementing SSL objectives.
- [memorilla](https://github.com/snap-stanford/memorilla), [Reef](https://github.com/Human-Agent-Society/reef), and [Honcho](https://github.com/plastic-labs/honcho) all train or reason over personal data centrally — exactly the kind of data federated protocols keep on-device. FedEpisodes deliberately stays out of the centralized agent-harness/memory territory; those systems remain complementary downstream consumers.
- [mini-AGI](https://github.com/volotat/mini-AGI) evidences community demand for resource-constrained continual learning on an 8GB-VRAM laptop, supporting the sizing of this harness to a single consumer GPU.

## Quickstart

```bash
pip install -e .            # torch, numpy, pyyaml
pip install -e ".[pml]"      # optional: pytorch-metric-learning losses and miners
pip install -e ".[ssl]"      # optional: lightly SSL losses
pip install -e ".[cifar]"    # optional: torchvision, for the cifar100 adapter
pip install -e ".[dev]"      # pytest

fedepisodes init-config                      # writes fedepisodes_config.yaml
fedepisodes run --config fedepisodes_config.yaml --output-dir results/
```

The default config (20 clients, Dirichlet(0.1) label skew, 10% participation, FedAvg) executes end-to-end by construction — see **Adaptive task streams** below for how extreme skew is handled without weakening the protocol. A minimal run is also possible without a config file via the Python API:

```python
from fedepisodes import RunConfig, run
result = run(RunConfig(n_clients=3, n_rounds=2, n_tasks=2, seed=0))
print(result.final_acc, result.bwt, result.total_uploaded_bytes)
```

Each run writes `results.json` (full trajectories, config snapshot, per-round byte counts, per-client transfer metrics), `rounds.csv` (per-round table), and prints a summary table. The primary dataset is an in-code synthetic few-shot dataset (seeded class-prototype images), so the harness runs anywhere with zero downloads; a CIFAR-100 adapter (torchvision) is included as the real-data path.

## Method

**Partitioning.** A dataset is split across `n_clients` simulated clients by one of:

- `dirichlet` — per-class Dirichlet(α) label skew (α → 0 extreme skew, α large near-balanced);
- `quantity` — Dirichlet quantity skew with uniform label proportions;
- `balanced` — stratified control split.

**Adaptive continual task streams.** Each client's classes are grouped into up to `n_tasks` disjoint groups; task `t` arrives at round `t * (n_rounds // k)`, so distributions shift over the federation. Task construction is **adaptive to each client's class budget**: every task receives at least `n_way` classes when the client has that many, so a class-rich client under balanced partitioning gets the full `n_tasks`-long stream while a class-poor client under extreme skew gets fewer, larger tasks. A client holding fewer than `n_way` classes is evaluated with the largest feasible episode width (≥ 2-way); a client holding a single class cannot be evaluated at all and is excluded from evaluation and from transfer metrics. Skipped evaluations are counted in `skipped_evals` and reported — under extreme label skew the task count itself becomes a measurable consequence of skew rather than a crash.

**Rounds.** Every round:

1. A fraction of clients is selected for participation (partial-participation schedule).
2. Each participant receives the global model (bytes recorded), trains locally on its currently-arrived tasks with a pluggable objective, and uploads its weights (bytes recorded). Under `strategy: local` there is no server and **zero communication bytes are recorded** — the no-federation lower bound is honestly zero-cost.
3. The server aggregates via **FedAvg** (sample-weighted mean), **FedProx** (FedAvg aggregation + client-side proximal regularizer toward the received global weights), **Reptile** (interpolation `new = (1-β)·global + β·client-mean`), or `local` (no aggregation).
4. Every client is evaluated on every one of its arrived tasks with N-way K-shot episodes (prototypical nearest-centroid classification), optionally preceded by **MAML-style personalization**: a few first-order gradient steps on the episode's support set through a fresh linear head over the embedding.

**Objectives.** Local training wraps any callable `loss(embeddings, labels)` — the pytorch-metric-learning convention. Built-in losses: `contrastive`, `triplet` (batch-hard), and `ntxent` (InfoNCE with embeddings L2-normalized to the unit sphere, the standard NT-Xent formulation). With `ssl: true`, labels are discarded, each sample is augmented twice, and per-sample identity labels are fed to the loss — turning `ntxent` into a label-free SimCLR-style objective. Plug-ins:

- `loss: "pml:TripletMarginLoss"` — any pytorch-metric-learning loss (`[pml]` extra);
- `miner: "pml:MultiSimilarityMiner"` — any pytorch-metric-learning miner, wired into the local loop as `loss(embeddings, labels, indices_tuple)` (`[pml]` extra; requires a `pml:` loss);
- `loss: "lightly:NTXentLoss"` — any `lightly.loss` objective, so SSL methods are used, not re-implemented (`[ssl]` extra).

**Metrics.** Per-round episode accuracy per task; **backward transfer** `BWT = mean_t(acc_final[t] − acc_at_arrival[t])` and **forward transfer** `FWT = mean_t(acc_at_arrival[t] − acc_round0[t])`, each computed **per client against that client's own arrival schedule** and averaged over evaluable clients (per-client values are exported); and exact communication accounting — uploaded/downloaded bytes per round computed from serialized tensor sizes.

**Sanity bounds.** `strategy: local` is the zero-communication, no-federation lower bound; a centralized upper bound is obtained by `n_clients: 1, partition: balanced`.

## Configuration

Key fields of `fedepisodes_config.yaml` (see `examples/config_small.yaml` and `fedepisodes init-config`):

| Field | Meaning |
|---|---|
| `dataset` | `synthetic` (default, zero-download) or `cifar100` (needs torchvision) |
| `n_clients`, `partition`, `dirichlet_alpha` | federation topology and label skew |
| `n_tasks`, `n_rounds` | continual stream length (per-client upper bound) and federation rounds |
| `strategy` | `fedavg`, `fedprox`, `reptile`, or `local` |
| `participation_fraction` | clients sampled per round |
| `loss`, `loss_kwargs`, `miner`, `miner_kwargs` | local objective and hard-example miner |
| `ssl` | label-free self-supervised mode (two augmented views, identity labels) |
| `n_way`, `k_shot`, `q_query`, `eval_episodes` | episode evaluation protocol (n_way is a per-task maximum) |
| `personalize_steps`, `personalize_lr` | MAML-style support-set adaptation (0 disables) |
| `seed`, `device` | reproducibility and hardware |

## Limitations

- **Simulation only.** Clients are simulated processes on one node; there is no networking, differential privacy, or secure aggregation. Production FL frameworks can consume this harness's protocol and outputs; real deployment is a follow-up.
- **Federated learning is a mature field.** The claim is not a new algorithm but a missing, reproducible *evaluation composition* for the federated + continual + few-shot + metric/SSL intersection.
- **Synthetic primary dataset.** The in-code synthetic benchmark exercises the protocol end-to-end but does not measure real visual difficulty. The `cifar100` adapter is plain torchvision CIFAR-100 — it does **not** implement the official CIFAR-FS train/val/test meta-class splits, so results on it are not directly comparable to published CIFAR-FS numbers; miniImageNet/tieredImageNet remain optional future adapters due to download/licensing friction.
- **PML scope.** pytorch-metric-learning **losses and miners** are pluggable; PML samplers (redundant for tiny per-client batches) and PML retrieval metrics are not wired into the config surface.
- **Adaptive tasks change stream length with skew.** Under extreme label skew a client may receive one large task instead of `n_tasks` small ones; BWT/FWT comparisons across skew levels compare per-client averages over differently-shaped streams. This is reported, not hidden.
- **Small backbones.** A ResNet-10-class small CNN is the only shipped backbone, sized for single-GPU benchmark matrices.
- **MAML personalization is first-order.** Inner adaptation uses plain SGD steps (no second-order derivatives), consistent with first-order MAML practice.

## Reproducibility

- Every run is fully seeded (NumPy, Python, PyTorch, and per-client/per-round derived seeds); identical config + seed ⇒ identical results on the same platform.
- `results.json` embeds the complete resolved config, per-round accuracy trajectories, the global (rounds × tasks) accuracy matrix, per-client accuracy matrices and arrival rounds, per-client and mean BWT/FWT, `skipped_evals`, and byte counts — enough to re-derive every summary number.
- The benchmark matrix (strategies × partitions × personalization × seeds) is a thin shell over `fedepisodes.run` with different `RunConfig`s; each README-adjacent number should be regenerated from a single seeded command, and none is claimed in advance.
