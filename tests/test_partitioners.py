"""Unit tests for client partitioners and adaptive task streams."""

import numpy as np
import pytest

from fedepisodes.data import (
    make_task_streams,
    partition_balanced,
    partition_dirichlet,
    partition_quantity,
)


def _labels(n_classes: int = 10, per_class: int = 50) -> np.ndarray:
    return np.repeat(np.arange(n_classes), per_class)


def _assert_exact_cover(parts, n_total):
    joined = np.concatenate(parts)
    assert joined.size == n_total
    assert np.array_equal(np.unique(joined), np.arange(n_total))


def test_dirichlet_preserves_all_indices_exactly_once():
    labels = _labels()
    parts = partition_dirichlet(labels, 5, 0.5, np.random.default_rng(0))
    _assert_exact_cover(parts, labels.size)


def test_dirichlet_high_alpha_is_near_balanced():
    labels = _labels()
    parts = partition_dirichlet(labels, 5, 100.0, np.random.default_rng(1))
    for c in np.unique(labels):
        class_idx = set(np.flatnonzero(labels == c).tolist())
        shares = [
            len(class_idx.intersection(p.tolist())) / len(class_idx) for p in parts
        ]
        assert max(shares) < 0.6, (
            "with alpha=100 the per-class split should be near-uniform; "
            f"got shares {shares}"
        )


def test_dirichlet_low_alpha_produces_label_skew():
    labels = _labels()
    parts = partition_dirichlet(labels, 5, 0.05, np.random.default_rng(2))
    max_share = 0.0
    for c in np.unique(labels):
        class_idx = set(np.flatnonzero(labels == c).tolist())
        shares = [
            len(class_idx.intersection(p.tolist())) / len(class_idx) for p in parts
        ]
        max_share = max(max_share, max(shares))
    assert max_share > 0.4, (
        "with alpha=0.05 some class should be concentrated on one client; "
        f"max observed share was {max_share}"
    )


def test_dirichlet_rejects_invalid_arguments():
    labels = _labels(n_classes=4, per_class=10)
    with pytest.raises(ValueError):
        partition_dirichlet(labels, 0, 0.5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        partition_dirichlet(labels, 3, 0.0, np.random.default_rng(0))


def test_quantity_partition_preserves_indices():
    labels = _labels()
    parts = partition_quantity(labels, 6, np.random.default_rng(3), concentration=0.5)
    _assert_exact_cover(parts, labels.size)


def test_balanced_partition_is_stratified():
    labels = _labels(n_classes=10, per_class=50)
    parts = partition_balanced(labels, 5)
    _assert_exact_cover(parts, labels.size)
    sizes = [p.size for p in parts]
    assert max(sizes) - min(sizes) <= 10  # each class differs by <=1 per client
    for c in range(10):
        counts = [int((labels[p] == c).sum()) for p in parts]
        assert max(counts) - min(counts) <= 1


def test_task_streams_arrivals_and_active_indices():
    labels = _labels(n_classes=8, per_class=20)
    parts = partition_balanced(labels, 2)
    streams = make_task_streams(parts, labels, n_tasks=4, n_rounds=8,
                                 rng=np.random.default_rng(0))
    for s in streams:
        assert len(s.task_classes) == 4
        assert s.arrival_rounds == [0, 2, 4, 6]
        # Before anything arrives beyond task 0, only task-0 classes are active.
        active = s.active_indices(labels, 0)
        task0 = s.task_indices(labels, 0)
        assert set(active.tolist()) == set(task0.tolist())
        # At the last round, every class of this client is active.
        active_last = s.active_indices(labels, 7)
        assert active_last.size == s.indices.size


def test_task_streams_respect_min_classes_per_task():
    # 12 classes with min_classes_per_task=5 -> only 2 tasks fit, each >= 5.
    labels = _labels(n_classes=12, per_class=10)
    parts = partition_balanced(labels, 1)
    streams = make_task_streams(parts, labels, n_tasks=4, n_rounds=8,
                                 rng=np.random.default_rng(0),
                                 min_classes_per_task=5)
    assert len(streams[0].task_classes) == 2
    assert all(len(g) >= 5 for g in streams[0].task_classes)
    assert streams[0].arrival_rounds == [0, 4]


def test_task_streams_single_task_when_few_classes():
    # A class-poor client gets one large task instead of infeasible small ones.
    labels = _labels(n_classes=3, per_class=10)
    parts = partition_balanced(labels, 1)
    streams = make_task_streams(parts, labels, n_tasks=4, n_rounds=4,
                                 rng=np.random.default_rng(0),
                                 min_classes_per_task=5)
    assert len(streams[0].task_classes) == 1
    assert streams[0].task_classes[0] == [0, 1, 2]
    assert streams[0].arrival_rounds == [0]


def test_task_streams_reject_invalid_arguments():
    labels = _labels(n_classes=4, per_class=10)
    parts = partition_balanced(labels, 2)
    with pytest.raises(ValueError):
        make_task_streams(parts, labels, 0, 5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        make_task_streams(parts, labels, 2, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        make_task_streams(parts, labels, 2, 5, np.random.default_rng(0),
                          min_classes_per_task=0)
